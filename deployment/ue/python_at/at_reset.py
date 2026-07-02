from modem import get_serial, at

ser = get_serial()

at_commands = list()

at_commands.extend([
    'AT',
    'AT+CFUN=1,1'
])

for cmd in at_commands:
    at(ser, cmd)
