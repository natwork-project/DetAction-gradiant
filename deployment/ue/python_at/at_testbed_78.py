from modem import get_serial, at
import time

# Abrir puerto serial
ser = get_serial()

# Lista de comandos AT
at_commands = [
    # Forzar solo NR5G
    'AT+QNWPREFCFG="mode_pref",NR5G',
    
    # Leer configuración actual de mode_pref
    'AT+QNWPREFCFG="mode_pref"',
    
    # Fijar banda n78
    'AT+QNWPREFCFG="nr5g_band",78',
    
    # Deshabilitar 4G
    'AT+QNWPREFCFG="nr5g_disable_mode",2',
    
    # Selección manual de PLMN privado
    'AT+COPS=1,2,"99970"',
    
    # Comprobaciones del registro y PDN
    'AT+CGREG?',
    'AT+COPS?',
    'AT+CGDCONT?',
    'AT+QIACT=1',
    'AT+QAICT?',
    'AT+CGPADDR'
]

# Función para enviar comando y mostrar todas las respuestas
def send_at_command(command):
    response = at(ser, command)
    if response:
        print(f'{command}:')
        for line in response:
            print(f'  {line}')
        print()
    else:
        # Algunos comandos tardan en responder, hacemos un pequeño wait
        print(f'{command}: No hay respuesta inmediata, esperando 2s...')
        time.sleep(2)
        # Intentamos leer de nuevo
        response = at(ser, command)
        if response:
            print(f'{command} (después de esperar):')
            for line in response:
                print(f'  {line}')
            print()
        else:
            print(f'{command}: sigue sin respuesta.\n')

# Ejecutar todos los comandos
for cmd in at_commands:
    send_at_command(cmd)

# Finalmente, consultar celda conectada
response = at(ser, 'AT+QENG="servingcell"')
if response:
    print('Información de la celda conectada:')
    for line in response:
        print(f'  {line}')
else:
    print('No hay información de celda conectada.')
