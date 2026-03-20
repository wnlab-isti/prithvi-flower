#!/python/venv/bin/python

import time
import os
import signal
import subprocess
import sys

log_file = "./log.txt"
pid = None
script_path = "flower-supernode"
log_file_fd = None
args = None
last_pos = 0

def start():
    
    global log_file_fd, script_path, pid, args
    print("Start")
    result = subprocess.Popen([script_path, *args], stdout=log_file_fd, stderr=log_file_fd, shell=False, text=True, close_fds=True)
    pid = result.pid
    print(f"pid={pid}")

    
def stop():
    
    global pid
    print("Stop")
    os.kill(pid, signal.SIGKILL)

    
def check_error():
    
    global log_file, last_pos
    error_found = False
    with open(log_file, 'r') as file:
        file.seek(last_pos)
        new_content = file.read()
        if new_content:
            print(new_content, end='')
            if "ERROR" in new_content:
                error_found = True
        last_pos = file.tell()
    return error_found




args = sys.argv[1:]


log_file_fd = open(log_file, "w")
start()            
    
while True:
    
    print("Sleeping")
    time.sleep(10)
    print("Checking")
    if check_error() == True:
        print("Error")
        stop()
        log_file_fd.close()
        log_file_fd = open(log_file, "w")
        last_pos = 0
        start()
        
    else: 
        print("No Error")
    
    

      
