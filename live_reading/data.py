import mmwave as mm
from mmwave.dataloader import DCA1000
from mmwave.dataloader import CMD
import serial
import time
import numpy as np

import socket

CLI_PORT = 'COM3'

dca = DCA1000()
#dca.configure()
#dca._send_command(CMD.CONFIG_FPGA_GEN_CMD_CODE)
#dca._send_command(CMD.RECORD_START_CMD_CODE)


cli = serial.Serial(CLI_PORT, 115200, timeout=1)
cli.write(b'sensorStart\n')
time.sleep(0.2)
print(cli.read_all().decode(errors='ignore'))

# try:
for i in range(0, 10):
    adc_data = dca.read(timeout=1)

    print(np.shape(adc_data))
    frame=dca.organize(adc_data, 192, 4, 256)
    print(frame[0][0][0])

    bin_file = "C:/Users/Chris/Desktop/dca_code/bin_file.bin"

    with open(bin_file, "wb") as file:
        file.write(frame.tobytes())

    time.sleep(1)



cli.write(b'sensorStop\n')
cli.close()
# finally:
    # cli.write(b'sensorStop\n')
    # cli.close()
    # dca.close()
