import csv
import random
import os

print("=== INICIANDO CONSOLIDACIÓN Y MEZCLA DEL DATASET ===")

# 1. IMPORTAR LAS LISTAS DESDE TUS ARCHIVOS MODULARES INDEPENDIENTES
# Asegúrate de que los nombres después de 'import' coincidan exactamente con las variables de tus archivos
try:
    from datos_criticos import datos_curados_criticos
    from datos_altos import datos_curados_altos
    from datos_medios import datos_curados_medios
    from datos_bajos import datos_curados_bajos
    print("¡Éxito! Se cargaron correctamente los 4 archivos independientes.")
except ImportError as e:
    print(f"\n[ERROR] No se pudo importar alguno de los archivos: {e}")
    print("Asegúrate de que este script esté en la misma carpeta que tus archivos .py")
    exit()

# 2. CONCATENAR TODAS LAS LISTAS EN UNA SOLA GRAN LISTA MAESTRA
datos_curados_totales = (
    datos_curados_criticos + 
    datos_curados_altos + 
    datos_curados_medios + 
    datos_curados_bajos
)

print(f"Total de registros detectados para unificación: {len(datos_curados_totales)} filas.")

# 3. MEZCLAR LAS FILAS COMPLETAMENTE AL AZAR
# Usamos seed(42) para que el desorden sea aleatorio pero reproducible en cada ejecución
random.seed(42)
random.shuffle(datos_curados_totales)

# 4. CREAR Y ESCRIBIR EL ARCHIVO CSV UNIFICADO
nombre_csv = 'dataset_tramites_yauyos.csv'

with open(nombre_csv, mode='w', newline='', encoding='utf-8') as archivo:
    writer = csv.writer(archivo)
    
    # Escribir la cabecera oficial requerida por el modelo
    writer.writerow([
        'dni', 
        'nombre_ciudadano', 
        'apellidos_ciudadano', 
        'edad', 
        'texto_solicitud', 
        'categoria_ia', 
        'prioridad_codigo'
    ])
    
    # Escribir cada una de las tuplas mezcladas
    for fila in datos_curados_totales:
        writer.writerow(fila)

print("=================================================================")
print(f"¡Listo! Se ha creado con éxito el archivo: '{nombre_csv}'")
print(f"Las {len(datos_curados_totales)} filas quedaron intercaladas aleatoriamente.")
print("=================================================================")