"""
*******************************************************************************

                                   GRADIANT

Copyright (c) 2021 by Gradiant. All rights reserved.
This code cannot be used, copied, modified and/or distributed without the
express permission of the authors
*******************************************************************************
@Project: modem
@Creator: Lucas Val Terón
@Creation Time: 04/05/2021 12:57:51
@Last Modified by: Lucas Val Terón <lval@gradiant.org>
@Last Modified time: 04/05/2021 12:57:51 pm
@Last Modified:
Modified By: Lucas Val Terón
*******************************************************************************
*******************************************************************************
@file: manager.py
@brief: -
*******************************************************************************
"""


from serial import Serial
from datetime import datetime
from loguru import logger as LOG
from time import sleep
from datetime import datetime
from json import loads, dumps

import iperf3
import subprocess
import numpy as np


def get_serial():
    ser = Serial(port="/dev/ttyUSB3", baudrate=115200)

    if ser.inWaiting():
        ser.flushInput()

    ser.timeout = 1.0
    return ser


def at(ser, command):
    ser.write("{}\r\n".format(command).encode())
    lines = ser.readlines()

    result = []
    for i in range(1, len(lines)):
        result.append(lines[i].decode().splitlines()[0])

    return result
