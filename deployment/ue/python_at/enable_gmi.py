"""
enable_gmi.py
 
Project: COM-PR-01491
 
Maintainer Aurora Paz Perez (apperez@gradiant.org)
Created @ 26/11/24 12:48:53.541000
 
Copyright (c) 2024 Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT)
All Rights Reserved
"""

from modem import at, get_serial

ser = get_serial()

at_commands = list()

at_commands.extend(
    [
        'AT+QCFG="usbnet",0',
    ]
)


for command in at_commands:
    response = at(ser, command)
    print(f"{command}: \n{response[0]}\n")
