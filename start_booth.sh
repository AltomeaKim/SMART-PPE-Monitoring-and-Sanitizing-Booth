#!/bin/bash
cd /home/capstonebooth/capstone_booth_app
source env/bin/activate
export DISPLAY=:0
export QT_QPA_PLATFORM=xcb
python3 main.py