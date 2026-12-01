import socket
import struct
import numpy as np

#goal: send a command to the DCA (read fpga version), record the response, and save it to a file

#the DCA speaks UDP
system_IP = "192.168.33.30" 
config_port = 4096 #for sending commands, response is received from same port

#the data port depends on the data type we're using
#for now, I think we want ADC data
ADC_data_port = 4098


READ_FPGA_VERSION_CMD_CODE = 0x0E
data_size = 0x00 #some commands send data (such as config commands)

# Purpose: Send a command to the DCA (such as read_fpga_version or playback_start)
# Arguments: cmd_code - 2 byte command code, see table 12 in the DCA datasheet 
#                      for a full list
#            data_size - 2 bytes. If using a command which does not send data, pass 0
# Prerequisites : socket must be created and bound to config_port and called as cmd_sock
# TODO: add functionality for data_size and data
def send_command(cmd_code):
    if  cmd_code > 0xff | cmd_code < 0x00:
        print("Invalid Command Code")
        exit()
    #command sending info
    #these are static
    command_header = 0xA55A
    command_footer = 0xEEAA
    data_size = 0x00 # for now
    PACKET_FORMAT = ">HHHH"
    packet = struct.pack(PACKET_FORMAT, command_header, cmd_code, data_size, command_footer)

    ###send the packet###
    cmd_sock.sendto(packet, (system_IP, config_port)) #we only ever send to config_port    
    print(f"Sent {packet.hex(' ')} to {system_IP}:{config_port}")

### Create the Socket ###
cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) #(AF_INET = IPv4, SOCK_DGRAM = UDP)
cmd_sock.bind((system_IP, config_port)) # so we can send and receive a command
data_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
data_sock.bind((system_IP, ADC_data_port))



#set up a timeout
timeout_duration = 3.0 # seconds
cmd_sock.settimeout(timeout_duration) 
data_sock.settimeout(timeout_duration)

#send command to cmd_socket
print("About to send command to read FPGA version")
send_command(READ_FPGA_VERSION_CMD_CODE)

print(f"Listening on IP {system_IP}:{config_port}")
#loop until we receive something
buffer_size = 1024
try:
    while True:
        data, addr = cmd_sock.recvfrom(buffer_size)
        print(f"Received from {addr}: {data}")
except socket.timeout:
    print("No data received.")

# header? expected (0xA55A) \xa5Z\x00
# command code\x0e
# success\x00\x00
# exit code: \xee\xaa'
