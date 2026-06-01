"""
Clasificador de Trámites Municipales
=====================================
Modelo: Red Neuronal Densa (Keras) + TF-IDF
Clases: BAJO, MEDIO, ALTO, CRITICO
Dataset: dataset_tramites_yauyos.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import seaborn as sns
import pickle

# ─────────────────────────────────────────────────────────────────
# 1. CARGAR DATASET DESDE CSV
# ─────────────────────────────────────────────────────────────────

df = pd.read_csv(
    "dataset_tramites_yauyos.csv",
    sep=",",
    encoding="utf-8"          # Si hay problemas, prueba encoding="latin-1"
)

print("="*50)
print("DATASET CARGADO")
print("="*50)
print(f"Total de registros: {len(df)}")
print(f"\nColumnas detectadas:\n{list(df.columns)}")
print(f"\nPrimeras filas:")
print(df.head(3).to_string())

# Verificar que las columnas clave existan
assert "texto_solicitud" in df.columns, "❌ No se encontró la columna 'texto_solicitud'"
assert "categoria_ia"    in df.columns, "❌ No se encontró la columna 'categoria_ia'"

# Limpiar categorías inválidas (ej: "CRITICO-4")
categorias_validas = ["BAJO", "MEDIO", "ALTO", "CRITICO"]
filas_antes = len(df)
df = df[df["categoria_ia"].isin(categorias_validas)]
print(f"Filas eliminadas por categoría inválida: {filas_antes - len(df)}")

print(f"\nDistribución de clases:")
print(df["categoria_ia"].value_counts().to_string())

# ─────────────────────────────────────────────────────────────────
# 2. EXTRAER TEXTOS Y ETIQUETAS
# ─────────────────────────────────────────────────────────────────

# Eliminar filas con texto o categoría vacíos
df = df.dropna(subset=["texto_solicitud", "categoria_ia"])
df["texto_solicitud"] = df["texto_solicitud"].astype(str).str.strip()

textos    = df["texto_solicitud"].tolist()
etiquetas = df["categoria_ia"].tolist()

print(f"\nRegistros tras limpieza: {len(textos)}")

# ─────────────────────────────────────────────────────────────────
# 3. VECTORIZACIÓN TF-IDF
# ─────────────────────────────────────────────────────────────────

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),       # unigramas y bigramas
    max_features=5000,        # vocabulario máximo
    sublinear_tf=True,        # suavizado logarítmico
    min_df=2,                 # ignorar términos que aparecen solo 1 vez
    strip_accents="unicode",
    analyzer="word"
)

X = tfidf.fit_transform(textos).toarray()
print(f"\nDimensión del vocabulario TF-IDF: {X.shape[1]} features")

# ─────────────────────────────────────────────────────────────────
# 4. ENCODING DE ETIQUETAS
# ─────────────────────────────────────────────────────────────────

le = LabelEncoder()
le.fit(["BAJO", "MEDIO", "ALTO", "CRITICO"])   # orden lógico forzado
y     = le.transform(etiquetas)
y_cat = keras.utils.to_categorical(y, num_classes=4)

print(f"\nClases codificadas: {list(le.classes_)}")
print(f"Mapeo: { {c: i for i, c in enumerate(le.classes_)} }")

# ─────────────────────────────────────────────────────────────────
# 5. SPLIT: 80% TRAIN / 10% VALIDACIÓN / 10% TEST
# ─────────────────────────────────────────────────────────────────

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42,
    stratify=np.argmax(y_temp, axis=1)
)

print(f"\nSplit del dataset:")
print(f"  Train:      {X_train.shape[0]} registros")
print(f"  Validación: {X_val.shape[0]} registros")
print(f"  Test:       {X_test.shape[0]} registros")

# ─────────────────────────────────────────────────────────────────
# 6. DEFINICIÓN DEL MODELO
# ─────────────────────────────────────────────────────────────────

def crear_modelo(input_dim: int, num_clases: int = 4) -> keras.Model:
    modelo = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        layers.Dense(128, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(64, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.Dropout(0.3),

        layers.Dense(num_clases, activation="softmax")
    ], name="ClasificadorTramites")

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return modelo

modelo = crear_modelo(X_train.shape[1])
modelo.summary()

# ─────────────────────────────────────────────────────────────────
# 7. CALLBACKS
# ─────────────────────────────────────────────────────────────────

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        filepath="mejor_modelo.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ─────────────────────────────────────────────────────────────────
# 8. ENTRENAMIENTO
# ─────────────────────────────────────────────────────────────────

print("\n" + "="*50)
print("ENTRENANDO EL MODELO...")
print("="*50)

historia = modelo.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────────────────────────
# 9. EVALUACIÓN SOBRE TEST SET
# ─────────────────────────────────────────────────────────────────

print("\n" + "="*50)
print("EVALUACIÓN FINAL (TEST SET)")
print("="*50)

loss, accuracy = modelo.evaluate(X_test, y_test, verbose=0)
print(f"Loss:     {loss:.4f}")
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

y_pred = np.argmax(modelo.predict(X_test), axis=1)
y_real = np.argmax(y_test, axis=1)

print("\nReporte de clasificación:")
print(classification_report(y_real, y_pred, target_names=list(le.classes_)))

# ─────────────────────────────────────────────────────────────────
# 10. GRÁFICOS
# ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Clasificador de Trámites Municipales - Yauyos", fontsize=14, fontweight="bold")

axes[0].plot(historia.history["accuracy"],     label="Train",      color="steelblue")
axes[0].plot(historia.history["val_accuracy"], label="Validación", color="orange")
axes[0].set_title("Accuracy por Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(historia.history["loss"],     label="Train",      color="steelblue")
axes[1].plot(historia.history["val_loss"], label="Validación", color="orange")
axes[1].set_title("Loss por Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

cm = confusion_matrix(y_real, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_,
    ax=axes[2]
)
axes[2].set_title("Matriz de Confusión")
axes[2].set_xlabel("Predicción")
axes[2].set_ylabel("Real")

plt.tight_layout()
plt.savefig("resultados_entrenamiento.png", dpi=150, bbox_inches="tight")
plt.show()
print("Gráfico guardado en: resultados_entrenamiento.png")

# ─────────────────────────────────────────────────────────────────
# 11. GUARDAR MODELO Y ARTEFACTOS
# ─────────────────────────────────────────────────────────────────

modelo.save("modelo_tramites.h5")
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("\nArchivos guardados:")
print("  modelo_tramites.h5  → modelo entrenado")
print("  tfidf_vectorizer.pkl   → vectorizador TF-IDF")
print("  label_encoder.pkl      → codificador de etiquetas")

# ─────────────────────────────────────────────────────────────────
# 12. FUNCIÓN DE INFERENCIA
# ─────────────────────────────────────────────────────────────────

def clasificar_solicitud(texto: str) -> dict:
    """
    Clasifica una descripción de trámite municipal.
    Returns: dict con categoría, confianza y probabilidades por clase.
    """
    vec   = tfidf.transform([texto]).toarray()
    probs = modelo.predict(vec, verbose=0)[0]
    idx   = np.argmax(probs)
    return {
        "categoria":  le.inverse_transform([idx])[0],
        "confianza":  f"{probs[idx]:.1%}",
        "probabilidades": {c: f"{p:.1%}" for c, p in zip(le.classes_, probs)}
    }

# ─── Prueba rápida ───────────────────────────────────────────────
if __name__ == "__main__":
    ejemplos = [
        "Solicito copia certificada del plano catastral actualizado del sector urbano San Antonio.",
        "Denuncia urgente por derrumbe de muro en zona escolar con niños en riesgo inminente.",
        "Requiero autorización para instalación de antena de telecomunicaciones en azotea.",
        "Consulta sobre los requisitos para licencia de funcionamiento de bodega."
    ]

    print("\n" + "="*50)
    print("EJEMPLOS DE CLASIFICACIÓN")
    print("="*50)
    for texto in ejemplos:
        r = clasificar_solicitud(texto)
        print(f"\nTexto:     {texto[:65]}...")
        print(f"Categoría: {r['categoria']}  |  Confianza: {r['confianza']}")
        print(f"Probs:     {r['probabilidades']}")