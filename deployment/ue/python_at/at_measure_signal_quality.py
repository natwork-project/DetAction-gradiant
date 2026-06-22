from modem import get_serial, at


ser=get_serial()

at_commands = list()

at_commands.extend([
    'AT+QENG="servingcell"'
    ])




for command in at_commands:
    response = at(ser,command)
    print(f'{command}: \n{response[0]}\n')
