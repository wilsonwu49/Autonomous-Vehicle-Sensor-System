import mmwave as mm
from mmwave.dataloader import DCA1000
from mmwave.dataloader import CMD
import serial
import time
import numpy as np

import socket

import logging
import os

CLI_PORT = 'COM3'
CFG_FILE = 'C:/Users/Chris/Desktop/dca_code/test.cfg'

#Configure Radar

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

cli.close()
print("Radar configuration completed.")

#Configure DCA
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_COM_PORT = "COM3"
SOCKET_TIMEOUT = 0.1  # seconds
BUFFER_SIZE = 2097152  # bytes
FRAME_QUEUE_TIMEOUT = 0.1  # seconds
PACKET_HEADER = (0xA55A).to_bytes(2, byteorder='little', signed=False)
PACKET_FOOTER = (0xEEAA).to_bytes(2, byteorder='little', signed=False)
PACKET_SIZE_ZERO = (0x00).to_bytes(2, byteorder='little', signed=False)
PACKET_SIZE_SIX = (0x06).to_bytes(2, byteorder='little', signed=False)

# FPGA Command Codes
CMD_INIT = (0x01).to_bytes(2, byteorder='little', signed=False)
CMD_CONFIG = (0x02).to_bytes(2, byteorder='little', signed=False)
CMD_SET_FPGA = (0x03).to_bytes(2, byteorder='little', signed=False)
CMD_GET_STATUS = (0x04).to_bytes(2, byteorder='little', signed=False)
CMD_START = (0x05).to_bytes(2, byteorder='little', signed=False)
CMD_STOP = (0x06).to_bytes(2, byteorder='little', signed=False)
CMD_RESET = (0x07).to_bytes(2, byteorder='little', signed=False)
CMD_DEBUG = (0x08).to_bytes(2, byteorder='little', signed=False)
CMD_CONNECT = (0x09).to_bytes(2, byteorder='little', signed=False)
CMD_SET_MODE = (0x0A).to_bytes(2, byteorder='little', signed=False)
CMD_SET_PACKET = (0x0B).to_bytes(2, byteorder='little', signed=False)
CMD_GET_CONFIG = (0x0C).to_bytes(2, byteorder='little', signed=False)
CMD_SET_PARAMS = (0x0D).to_bytes(2, byteorder='little', signed=False)
CMD_GET_VERSION = (0x0E).to_bytes(2, byteorder='little', signed=False)

# FPGA Configuration Data
FPGA_CONFIG_DATA = (0x01020102031e).to_bytes(6, byteorder='big', signed=False)
PACKET_CONFIG_DATA = (0xc005350c0000).to_bytes(6, byteorder='big', signed=False)

# Network Configuration
RADAR_HOST = '192.168.33.30'
RADAR_DATA_PORT = 4098
RADAR_CONFIG_PORT = 4096
FPGA_CONFIG_HOST = '192.168.33.180'
FPGA_CONFIG_PORT = 4096

# Network addresses
data_address = (RADAR_HOST, RADAR_DATA_PORT)
config_address = (RADAR_HOST, RADAR_CONFIG_PORT)
fpga_address = (FPGA_CONFIG_HOST, FPGA_CONFIG_PORT)

def initialize_fpga() -> socket.socket:
    """Initialize FPGA with retry mechanism and proper error handling."""
    command_sequence = ['9', 'E', '3', 'B', '5', '6']
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        print('socket set up')
        
        try:
            sock.bind(config_address)
            print('socket bound')
        except OSError as e:
            logger.error(f"Failed to bind socket: {e}")
            try:
                import psutil
                current_pid = os.getpid()
                for proc in psutil.process_iter(['pid', 'name', 'connections']):
                    if proc.info['name'] == 'python.exe' and proc.pid != current_pid:
                        try:
                            connections = proc.net_connections()
                            for conn in connections:
                                if conn.laddr.port == config_address[1]:
                                    logger.info(f"Terminating process {proc.pid}")
                                    proc.terminate()
                                    proc.wait(timeout=3)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                
                time.sleep(1)
                sock.bind(config_address)
            except Exception as bind_error:
                logger.error(f"Could not bind socket: {bind_error}")
                raise
        
        for command in command_sequence[:5]:
            sock.sendto(create_command_packet(command), fpga_address)
            print('sending command: ', command)
            try:
                msg, server = sock.recvfrom(2048)
                print(msg)
            except socket.timeout:
                logger.warning(f"Timeout waiting for FPGA response on command {command}")
            time.sleep(0.1)
        
        return sock
    
    except Exception as e:
        logger.error(f"Failed to initialize FPGA: {e}")
        if 'sock' in locals():
            sock.close()
        raise

def create_command_packet(command_code: str) -> bytes:
    """Create a command packet for FPGA communication."""
    if command_code == '9':
        return PACKET_HEADER + CMD_CONNECT + PACKET_SIZE_ZERO + PACKET_FOOTER
    elif command_code == 'E':
        return PACKET_HEADER + CMD_GET_VERSION + PACKET_SIZE_ZERO + PACKET_FOOTER
    elif command_code == '3':
        return PACKET_HEADER + CMD_SET_FPGA + PACKET_SIZE_SIX + FPGA_CONFIG_DATA + PACKET_FOOTER
    elif command_code == 'B':
        return PACKET_HEADER + CMD_SET_PACKET + PACKET_SIZE_SIX + PACKET_CONFIG_DATA + PACKET_FOOTER
    elif command_code == '5':
        return PACKET_HEADER + CMD_START + PACKET_SIZE_ZERO + PACKET_FOOTER
    elif command_code == '6':
        return PACKET_HEADER + CMD_STOP + PACKET_SIZE_ZERO + PACKET_FOOTER
    else:
        return b'NULL'

# Initialize system
fpga_socket = initialize_fpga()

fpga_socket.sendto(create_command_packet('6'), fpga_address)
fpga_socket.close()

print('Done with DCA config')

# Record Data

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
