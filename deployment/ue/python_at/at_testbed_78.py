from modem import get_serial, at


ser=get_serial()

at_commands = list()

at_commands.extend([
    'AT+QNWPREFCFG="mode_pref",NR5G',
    'AT+QNWPREFCFG="mode_pref"',    
    'AT+QNWPREFCFG="nr5g_band",78',
    'AT+QNWPREFCFG="nr5g_disable_mode",2'
    #'AT+QSLICECFG=1,1,"1"'
    # 'AT+CGREG?',
    # 'AT+COPS?',
    # 'AT+CGDCONT?',
    # 'AT+QIACT=1',
    # 'AT+QAICT?',
    # 'AT+CGPADDR'
    ])




for command in at_commands:
    response = at(ser,command)
    print(f'{command}: \n{response[0]}\n')
