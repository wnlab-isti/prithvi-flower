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
    
    global log_file
    with open(log_file, 'r') as file:
        for line in file.readlines():
            if line.find("ERROR") != -1:
                return True
    return False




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
        start()
        
    else: 
        print("No Error")
    
    

      
