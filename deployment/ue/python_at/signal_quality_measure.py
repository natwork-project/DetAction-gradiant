from modem import get_serial, at
from datetime import datetime
import sys, subprocess, shlex


ser=get_serial()


response = at(ser,'AT+QENG="servingcell"')
parameters = response[0].split(',')
print(f'{response}\n')
print(f'RSRP: {parameters[12]}; RSRQ: {parameters[13]}; SINR: {parameters[14]}')


f = open(f'./results/point_{sys.argv[1]}.txt','a')

f.write(f'[{datetime.now().strftime("%H:%M:%S")}]: {response}\n')
f.write(f'[{datetime.now().strftime("%H:%M:%S")}]: RSRP: {parameters[12]}\n')
f.write(f'[{datetime.now().strftime("%H:%M:%S")}]: RSRQ: {parameters[13]}\n')
f.write(f'[{datetime.now().strftime("%H:%M:%S")}]: SINR: {parameters[14]}\n\n')
f.close()

