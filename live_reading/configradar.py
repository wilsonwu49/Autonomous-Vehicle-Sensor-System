import serial
import time

CLI_PORT = 'COM3'
CFG_FILE = 'C:/Users/Chris/Desktop/dca_code/test.cfg'

cli = serial.Serial(CLI_PORT, 115200, timeout=1)
cli.write(b'sensorStop\n')

time.sleep(0.1)

with open(CFG_FILE) as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('%'):
            cli.write((line + '\n').encode())
            print(">>", line)
            time.sleep(0.05)
            resp = cli.read_all().decode(errors='ignore')
            print(resp.strip())
            if 'Done' not in resp:
                raise RuntimeError("Radar rejected: " + line)

print("Radar configuration completed.")


