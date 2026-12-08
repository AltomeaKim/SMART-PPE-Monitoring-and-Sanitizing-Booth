import os
import time
import math
import threading
from math import ceil
from datetime import datetime
import numpy as np
import cv2
from ultralytics import YOLO
import pygame
import serial
import database

# --- 1. SYSTEM SETUP & ENVIRONMENT ---
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["DISPLAY"] = ":0"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

# Route audio specifically to USB speaker DS10 via ALSA
os.environ["SDL_AUDIODRIVER"] = "alsa"
os.environ["AUDIODEV"] = "plughw:DS10,0"

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)

# --- INITIALIZE DATABASE & DIRECTORIES ON STARTUP ---
database.init_db()
os.makedirs("reports", exist_ok=True)  # This ensures the reports folder is created immediately
access_logs = database.fetch_recent_inspections(limit=500)
print(f"Loaded {len(access_logs)} historical inspection records from SQLite database.")

MODEL_PATH = "/home/capstonebooth/capstone_booth_app/my_model.pt"
ICON_DIR = "/home/capstonebooth/capstone_booth_app/icons"
SOUND_DIR = "/home/capstonebooth/capstone_booth_app/Buzzer"

# --- ROBUST SERIAL CONNECTION MANAGER (AUTO-RECOVERY & OFFLINE TOLERANT) ---
esp_serial = None
last_serial_retry = 0
solenoid_off_time = 0

def connect_serial():
    global esp_serial
    try:
        if esp_serial and esp_serial.is_open:
            return True
        esp_serial = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
        time.sleep(1)
        print("Successfully connected to ESP32 on /dev/ttyUSB0")
        return True
    except Exception:
        esp_serial = None
        return False

def send_esp_command(command):
    global esp_serial, last_serial_retry
    if not esp_serial or not esp_serial.is_open:
        if time.time() - last_serial_retry > 3.0:
            last_serial_retry = time.time()
            connect_serial()
        return "DISCONNECTED"
    
    try:
        esp_serial.write((command + "\n").encode('utf-8'))
        time.sleep(0.05)
        if esp_serial.in_waiting > 0:
            return esp_serial.readline().decode('utf-8').strip()
    except Exception as e:
        print(f"Serial write error (Device loose/unplugged): {e}")
        esp_serial = None
    return "DISCONNECTED"

def fetch_real_sensors():
    global esp_serial
    if not esp_serial or not esp_serial.is_open:
        connect_serial()
        return 50.0, 0.0
    
    try:
        esp_serial.write(b"GET_SENSORS\n")
        line = esp_serial.readline().decode('utf-8').strip()
        if line.startswith("SENSOR_DATA:"):
            parts = line.replace("SENSOR_DATA:", "").split(",")
            return float(parts[0]), float(parts[1])
    except Exception:
        esp_serial = None
    return 50.0, 0.0

def overlay_png(bg_img, icon_img, x, y, target_size=(40, 40)):
    if icon_img is None:
        return bg_img
    icon_resized = cv2.resize(icon_img, target_size, interpolation=cv2.INTER_AREA)
    if icon_resized.shape[2] == 4:
        alpha_s = icon_resized[:, :, 3] / 255.0
        alpha_l = 1.0 - alpha_s
        h, w = icon_resized.shape[:2]
        if y + h > bg_img.shape[0] or x + w > bg_img.shape[1]:
            return bg_img
        for c in range(0, 3):
            bg_img[y:y+h, x:x+w, c] = (alpha_s * icon_resized[:, :, c] + alpha_l * bg_img[y:y+h, x:x+w, c])
    else:
        h, w = icon_resized.shape[:2]
        bg_img[y:y+h, x:x+w] = icon_resized[:, :, :3]
    return bg_img

# --- RESILIENT AUDIO INITIALIZATION (WORKS WITHOUT SPEAKER) ---
audio_enabled = False
sound_pass = None
sound_fail = None

try:
    pygame.mixer.init()
    sound_pass = pygame.mixer.Sound(os.path.join(SOUND_DIR, "Correct Sound Effect.mp3"))
    sound_fail = pygame.mixer.Sound(os.path.join(SOUND_DIR, "Wrong Answer Sound effect.mp3"))
    audio_enabled = True
    print("Audio initialized successfully with USB speaker DS10.")
except Exception as e:
    print(f"Warning: Audio device/speaker DS10 not detected ({e}). Running booth in silent mode.")

def play_sound(is_success):
    if audio_enabled:
        try:
            (sound_pass if is_success else sound_fail).play()
        except Exception:
            pass

icons = {
    "facemask": cv2.imread(os.path.join(ICON_DIR, "facemask.png"), cv2.IMREAD_UNCHANGED),
    "gloves":   cv2.imread(os.path.join(ICON_DIR, "gloves.png"), cv2.IMREAD_UNCHANGED),
    "hairnet":  cv2.imread(os.path.join(ICON_DIR, "hairnet.png"), cv2.IMREAD_UNCHANGED),
    "labcoat":  cv2.imread(os.path.join(ICON_DIR, "labcoat.png"), cv2.IMREAD_UNCHANGED),
    "shoe cover": cv2.imread(os.path.join(ICON_DIR, "footwear.png"), cv2.IMREAD_UNCHANGED),
    "granted":  cv2.imread(os.path.join(ICON_DIR, "granted.png"), cv2.IMREAD_UNCHANGED),
    "denied":   cv2.imread(os.path.join(ICON_DIR, "denied.png"), cv2.IMREAD_UNCHANGED)
}

print("Loading YOLO models...")
model = YOLO(MODEL_PATH)
pose_model = YOLO('yolov8n-pose.pt') 

current_mode = "LIVE" 
ui_view = "USER" 
admin_pin_input = ""
ADMIN_SECRET_PIN = "123456"

setup_completed = False

RECOVERY_COLOR_ANSWER = "BLUE"
RECOVERY_MAIDEN_ANSWER = "SMITH"
recovery_step = 1  
recovery_input = ""

display_cam_frame = None
status_text = "STANDBY"
status_color = (139, 131, 122)
detected_list = []
glove_count = 0
reset_time = 0
processing_start_time = 0
min_processing_duration = 1.0  
inference_ready = False

countdown_start_time = 0
COUNTDOWN_DURATION = 3.0  
trigger_scanned = False
latest_keypoints = None
frame_counter = 0

base_requirements = ["hairnet", "facemask", "labcoat", "shoe cover"]

access_logs = []  
manual_logs = []  
sensor_history_fluid = [50.0] * 40
sensor_history_flow = [0.0] * 40
confidence_history = [0.0] * 40
speed_history = [0.8] * 40
last_sensor_fetch = 0

mouse_pos = (0, 0)

relay_states = {
    21: False, 19: False, 18: False, 32: False, 33: False, 
    25: False, 26: False, 27: False, 15: False, 2: False
}

BG_COLOR = (18, 18, 22)
PANEL_BG = (30, 32, 40)
PANEL_BORDER = (55, 60, 75)
TEXT_PRIMARY = (240, 240, 245)
TEXT_MUTED = (140, 145, 160)
COLOR_GREEN = (46, 204, 113)
COLOR_RED = (231, 76, 60)
COLOR_ORANGE = (243, 156, 18)
COLOR_CYAN = (0, 210, 255)
COLOR_WATER = (52, 152, 219)

exit_requested = False

def export_pdf_report(report_type):
    try:
        import os
        from datetime import datetime
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        os.makedirs("reports", exist_ok=True)
        now = datetime.now()

        if report_type.lower() == 'daily':
            period_key = now.strftime('%Y-%m-%d')
            filename = f"reports/SMART_PPE_Daily_Report_{period_key}.pdf"
            window_str = f"{now.strftime('%m/%d/%Y')} (Last 24 Hours)"
        elif report_type.lower() == 'weekly':
            period_key = now.strftime('%Y-W%V')
            filename = f"reports/SMART_PPE_Weekly_Report_{period_key}.pdf"
            window_str = f"Week {now.strftime('%V, %Y')}"
        else:
            period_key = now.strftime('%Y-%m')
            filename = f"reports/SMART_PPE_Monthly_Report_{period_key}.pdf"
            window_str = f"{now.strftime('%B %Y')}"

        doc = SimpleDocTemplate(filename, pagesize=letter, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
        story = []
        styles = getSampleStyleSheet()

        PRIMARY_COLOR = colors.HexColor('#1B365D')
        BORDER_COLOR = colors.HexColor('#BDC3C7')
        BG_LIGHT = colors.HexColor('#F8F9FA')

        title_style = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontSize=15, leading=18, textColor=PRIMARY_COLOR, fontName='Helvetica-Bold')
        sub_style = ParagraphStyle('DocSub', parent=styles['Normal'], fontSize=8.5, leading=11, textColor=colors.HexColor('#555555'))
        h2_style = ParagraphStyle('SectionHeading', parent=styles['Heading2'], fontSize=10.5, leading=13, textColor=PRIMARY_COLOR, fontName='Helvetica-Bold', spaceBefore=6, spaceAfter=3)
        body_style = ParagraphStyle('BodyText', parent=styles['Normal'], fontSize=8.5, leading=11, textColor=colors.HexColor('#333333'))
        cell_style = ParagraphStyle('CellText', parent=styles['Normal'], fontSize=8, leading=10, textColor=colors.HexColor('#2C3E50'))
        cell_bold = ParagraphStyle('CellBold', parent=styles['Normal'], fontSize=8, leading=10, textColor=PRIMARY_COLOR, fontName='Helvetica-Bold')

        # Header
        story.append(Paragraph("<b>SMART PPE MONITORING AND SANITIZING BOOTH</b>", title_style))
        story.append(Paragraph(f"<b>Report Type:</b> {report_type.upper()} REPORT &nbsp;|&nbsp; <b>Station ID:</b> BOOTH-09 &nbsp;|&nbsp; <b>Generated:</b> {now.strftime('%m/%d/%Y, %I:%M:%S %p')}", sub_style))
        story.append(Spacer(1, 4))
        story.append(HRFlowable(width="100%", thickness=1.5, color=PRIMARY_COLOR, spaceAfter=6))

        # Metrics Table
        total_granted = sum(1 for l in access_logs if l['status'] == 'GRANTED')
        total_denied = sum(1 for l in access_logs if l['status'] == 'DENIED')
        total_attempts = total_granted + total_denied
        compliance_pct = (total_granted / total_attempts * 100) if total_attempts > 0 else 0.0
        latest_water = sensor_history_fluid[-1] if 'sensor_history_fluid' in globals() and sensor_history_fluid else 50.0

        param_data = [
            [Paragraph("<b>Reporting Window</b>", cell_bold), Paragraph(window_str, cell_style), Paragraph("<b>Total Inspections</b>", cell_bold), Paragraph(str(total_attempts), cell_style)],
            [Paragraph("<b>Access Granted</b>", cell_bold), Paragraph(f"<font color='#27AE60'><b>{total_granted}</b></font>", cell_style), Paragraph("<b>Compliance Rate</b>", cell_bold), Paragraph(f"<b>{compliance_pct:.1f}%</b>", cell_style)],
            [Paragraph("<b>Access Denied</b>", cell_bold), Paragraph(f"<font color='#C0392B'><b>{total_denied}</b></font>", cell_style), Paragraph("<b>Sanitizer Level</b>", cell_bold), Paragraph(f"{latest_water:.1f}%", cell_style)]
        ]
        param_table = Table(param_data, colWidths=[130, 140, 130, 140])
        param_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), BG_LIGHT),
            ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]))
        story.append(param_table)
        story.append(Spacer(1, 8))

        # Summary
        story.append(Paragraph("1. Operational Compliance & Sanitizing Summary", h2_style))
        summary_text = (
            f"During this <b>{report_type}</b> reporting window, the booth processed <b>{total_attempts}</b> compliance evaluations. "
            f"<b>{total_granted}</b> personnel passed full PPE verification and received automated mist sanitization. "
            f"Access was denied <b>{total_denied}</b> times due to missing compliance items."
        )
        story.append(Paragraph(summary_text, body_style))
        story.append(Spacer(1, 8))

        # Inspection Log Table
        story.append(Paragraph("2. Detailed PPE Inspection Log", h2_style))
        table_rows = [[
            Paragraph("<b>Timestamp</b>", cell_bold),
            Paragraph("<b>Result</b>", cell_bold),
            Paragraph("<b>Speed</b>", cell_bold),
            Paragraph("<b>Confidence</b>", cell_bold),
            Paragraph("<b>Missing PPE Items / Notes</b>", cell_bold)
        ]]

        for log in (access_logs[-35:] if access_logs else []):
            scolor = "#27AE60" if log['status'] == 'GRANTED' else "#C0392B"
            missing_str = "None (All Verified)" if not log['missing'] else ", ".join(log['missing'])
            table_rows.append([
                Paragraph(log['timestamp'], cell_style),
                Paragraph(f"<font color='{scolor}'><b>{log['status']}</b></font>", cell_style),
                Paragraph(f"{log['speed']:.2f}s", cell_style),
                Paragraph(f"{log['confidence']*100:.1f}%", cell_style),
                Paragraph(missing_str, cell_style)
            ])

        log_table = Table(table_rows, colWidths=[110, 60, 65, 70, 235])
        log_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), PRIMARY_COLOR),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_LIGHT])
        ]))
        story.append(log_table)
        story.append(Spacer(1, 10))

        # Footer
        story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceAfter=3))
        story.append(Paragraph(f"<b>SMART PPE MONITORING BOOTH</b> &nbsp;|&nbsp; SQLite Persistent Storage &nbsp;|&nbsp; File: <i>{os.path.basename(filename)}</i>", sub_style))

        doc.build(story)
        database.record_export(report_type, period_key, filename)
        print(f"Report exported successfully: {filename}")
        manual_logs.append({'timestamp': now.strftime('%Y-%m-%d %H:%M:%S'), 'action': f'Exported {report_type} PDF ({filename})'})
        
    except Exception as e:
        print(f"Error exporting PDF report: {e}")
        manual_logs.append({'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'action': f'Failed PDF export: {e}'})

def mouse_click_handler(event, x, y, flags, param):
    global ui_view, exit_requested, admin_pin_input, manual_logs, recovery_step, recovery_input, setup_completed, mouse_pos, relay_states
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_pos = (x, y)
    elif event == cv2.EVENT_LBUTTONDOWN:
        if 1580 <= x <= 1740 and 22 <= y <= 72:
            if ui_view == "USER":
                if not setup_completed:
                    ui_view = "ADMIN_INITIAL_SETUP"
                else:
                    ui_view = "ADMIN_PIN"
                admin_pin_input = ""
            else:
                ui_view = "USER"
        
        elif 1765 <= x <= 1880 and 22 <= y <= 72:
            print("Exit requested. Shutting down...")
            send_esp_command("ALL_OFF")
            for pin in relay_states:
                relay_states[pin] = False
            exit_requested = True

        elif ui_view == "ADMIN_INITIAL_SETUP":
            if 800 <= x <= 1120 and 700 <= y <= 770:
                setup_completed = True
                ui_view = "ADMIN_DASHBOARD"
                manual_logs.append({'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'action': 'Completed Initial Security Challenge Setup'})

        elif ui_view == "ADMIN_PIN":
            buttons = [
                ('1', 810, 470), ('2', 960, 470), ('3', 1110, 470),
                ('4', 810, 570), ('5', 960, 570), ('6', 1110, 570),
                ('7', 810, 670), ('8', 960, 670), ('9', 1110, 670),
                ('C', 810, 770), ('0', 960, 770), ('OK', 1110, 770)
            ]
            for btn, bx, by in buttons:
                if bx - 50 <= x <= bx + 50 and by - 35 <= y <= by + 35:
                    if btn == 'C':
                        admin_pin_input = ""
                    elif btn == 'OK':
                        if admin_pin_input == ADMIN_SECRET_PIN:
                            ui_view = "ADMIN_DASHBOARD"
                            manual_logs.append({'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'action': 'Admin logged in successfully'})
                        else:
                            admin_pin_input = "ERR"
                    else:
                        if admin_pin_input == "ERR" or len(admin_pin_input) >= 6:
                            admin_pin_input = ""
                        admin_pin_input += btn

            if 780 <= x <= 1140 and 830 <= y <= 885:
                ui_view = "ADMIN_RECOVERY"
                recovery_step = 1
                recovery_input = ""

        elif ui_view == "ADMIN_RECOVERY":
            if recovery_step == 1:
                colors = [("RED", 750, 500), ("BLUE", 970, 500), ("GREEN", 750, 620), ("YELLOW", 970, 620)]
                for col, bx, by in colors:
                    if bx - 100 <= x <= bx + 100 and by - 40 <= y <= by + 40:
                        if col == RECOVERY_COLOR_ANSWER:
                            recovery_step = 2
                            recovery_input = ""
                        else:
                            recovery_input = "WRONG ANSWER"
            elif recovery_step == 2:
                names = [("DAVIS", 750, 500), ("SMITH", 970, 500), ("JOHNSON", 750, 620), ("MILLER", 970, 620)]
                for nam, bx, by in names:
                    if bx - 100 <= x <= bx + 100 and by - 40 <= y <= by + 40:
                        if nam == RECOVERY_MAIDEN_ANSWER:
                            ui_view = "ADMIN_DASHBOARD"
                            manual_logs.append({'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'action': 'Admin recovered PIN via Security Questions'})
                        else:
                            recovery_input = "WRONG ANSWER"
            
            if 1580 <= x <= 1740 and 22 <= y <= 72:
                ui_view = "ADMIN_PIN"

        elif ui_view in ["ADMIN_DASHBOARD", "ADMIN_LOGS", "ADMIN_CONTROLS"]:
            if 40 <= x <= 340 and 100 <= y <= 150:
                ui_view = "ADMIN_DASHBOARD"
            elif 360 <= x <= 660 and 100 <= y <= 150:
                ui_view = "ADMIN_LOGS"
            elif 680 <= x <= 980 and 100 <= y <= 150:
                ui_view = "ADMIN_CONTROLS"

            if ui_view == "ADMIN_DASHBOARD":
                btn_y = 900
                btn_w, btn_h = 240, 70
                if btn_y <= y <= btn_y + btn_h:
                    if 1050 <= x <= 1050 + btn_w:
                        export_pdf_report("Daily")
                    elif 1320 <= x <= 1320 + btn_w:
                        export_pdf_report("Weekly")
                    elif 1590 <= x <= 1590 + btn_w:
                        export_pdf_report("Monthly")

            if ui_view == "ADMIN_CONTROLS":
                relays_to_control = [
                    (21, "DC CH1: Vacant"), (19, "DC CH2: Solenoid Lock"),
                    (18, "DC CH3: Ultrasonic Mist"), (32, "DC CH4: Ultrasonic Mist"),
                    (33, "DC CH5: Ultrasonic Mist"), (25, "DC CH6: Ultrasonic Mist"),
                    (26, "DC CH7: Red Light"), (27, "DC CH8: Green Light"),
                    (15, "AC CH1: Blower"), (2, "AC CH2: Waterpump")
                ]
                rx, ry = 60, 280
                for idx, (pin, label) in enumerate(relays_to_control):
                    bx = rx + (idx % 4) * 440
                    by = ry + (idx // 4) * 120
                    if bx <= x <= bx + 400 and by <= y <= by + 90:
                        relay_states[pin] = not relay_states[pin]
                        state_str = "ON" if relay_states[pin] else "OFF"
                        send_esp_command(f"RELAY:{pin}:{state_str}")
                        manual_logs.append({'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'action': f'Toggled {label} (Pin {pin}) to {state_str}'})

def process_snapshot(combined_frame):
    global detected_list, glove_count, status_text, status_color, display_cam_frame, inference_ready, access_logs, relay_states, solenoid_off_time
    
    start_time = time.time()
    local_detected = []
    local_glove_count = 0

    results_main = model.predict(source=combined_frame, conf=0.40, imgsz=416, verbose=False)
    annotated_frame = results_main[0].plot()

    confs = []
    for r in results_main:
        for box in r.boxes:
            label = model.names[int(box.cls[0])].lower()
            if label in ["shoecover", "shoe_cover", "shoecovers", "shoes", "shoe", "footwear"]:
                label = "shoe cover"
            local_detected.append(label)
            confs.append(float(box.conf[0]))
            if label in ["gloves", "glove"]:
                local_glove_count += 1

    avg_conf = float(np.mean(confs)) if confs else 0.5
    elapsed_time = time.time() - start_time

    detected_list = list(set(local_detected))
    glove_count = local_glove_count
    
    base_complete = all(item in detected_list for item in base_requirements)
    gloves_complete = (glove_count >= 2)
    
    timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    if base_complete and gloves_complete:
        status_text = "ACCESS GRANTED"
        status_color = COLOR_GREEN
        send_esp_command("GRANT_ACCESS")
        
        # Green LED ON (pin 27), Red LED OFF (pin 26)
        relay_states[27] = True
        relay_states[26] = False
        send_esp_command("RELAY:27:ON")
        send_esp_command("RELAY:26:OFF")
        
        # Energize the solenoid (pin 19) to unlock for exactly 5 seconds
        relay_states[19] = True
        send_esp_command("RELAY:19:ON")
        solenoid_off_time = time.time() + 5.0
        
        # --- 1. Log the GRANTED inspection to database ---
        database.log_inspection(timestamp_str, 'GRANTED', avg_conf, elapsed_time, [])
        access_logs = database.fetch_recent_inspections(limit=500)
        
    else:
        status_text = "ACCESS DENIED"
        status_color = COLOR_RED
        send_esp_command("DENY_ACCESS")
        
        # Red LED ON (pin 26), Green LED OFF (pin 27)
        relay_states[26] = True
        relay_states[27] = False
        send_esp_command("RELAY:26:ON")
        send_esp_command("RELAY:27:OFF")
        
        # Solenoid power OFF and door remains locked
        relay_states[19] = False
        send_esp_command("RELAY:19:OFF")
        solenoid_off_time = 0
        
        missing_items = [req for req in base_requirements if req not in detected_list]
        if glove_count < 2:
            missing_items.append(f"Gloves ({glove_count}/2)")

        # --- 1. Log the DENIED inspection to database ---
        database.log_inspection(timestamp_str, 'DENIED', avg_conf, elapsed_time, missing_items)
        access_logs = database.fetch_recent_inspections(limit=500)

    confidence_history.pop(0)
    confidence_history.append(avg_conf * 100)
    speed_history.pop(0)
    speed_history.append(elapsed_time)

    display_cam_frame = annotated_frame
    inference_ready = True  

CAM_W, CAM_H = 900, 480

class CameraStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if self.stream.isOpened():
            self.stream.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.grabbed, self.frame = self.stream.read() if self.stream.isOpened() else (False, None)
        self.stopped = False
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if self.stream.isOpened():
                grabbed, frame = self.stream.read()
                if grabbed:
                    self.grabbed = grabbed
                    self.frame = cv2.resize(frame, (CAM_W, CAM_H))
                else:
                    time.sleep(0.005)
            else:
                time.sleep(0.01)

    def read(self):
        return self.grabbed, self.frame

    def release(self):
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

print("Probing video devices...")
def get_capture_devices():
    devices = []
    v4l_dir = "/sys/class/video4linux"
    if os.path.exists(v4l_dir):
        for dev in sorted(os.listdir(v4l_dir)):
            if dev.startswith("video"):
                idx = int(dev.replace("video", ""))
                devices.append(idx)
    return devices if devices else [0, 1]

available_indices = get_capture_devices()
cap0_dev = 0
cap1_dev = None
for index in available_indices:
    if index == 0:
        continue
    test_cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if test_cap.isOpened():
        ret, test_frame = test_cap.read()
        if ret:
            cap1_dev = index
            test_cap.release()
            break
        test_cap.release()

stream0 = CameraStream(0)
stream1 = CameraStream(cap1_dev) if cap1_dev is not None else None

window_name = "PPE Monitoring and Sanitizing Booth UI"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.setMouseCallback(window_name, mouse_click_handler)

connect_serial()
# Ensure both LEDs and solenoid lock are OFF during initial startup/standby
relay_states[26] = False
relay_states[27] = False
relay_states[19] = False
send_esp_command("RELAY:26:OFF")
send_esp_command("RELAY:27:OFF")
send_esp_command("RELAY:19:OFF")

while True:
    if exit_requested:
        break

    # Ensure solenoid lock power turns OFF after exactly 5 seconds
    if solenoid_off_time > 0 and time.time() > solenoid_off_time:
        relay_states[19] = False
        send_esp_command("RELAY:19:OFF")
        solenoid_off_time = 0

    ret0, frame0 = stream0.read()
    ret1, frame1 = stream1.read() if stream1 is not None else (False, None)

    if frame0 is not None and frame1 is not None:
        live_combined = cv2.vconcat([frame0, frame1])
    elif frame0 is not None:
        live_combined = cv2.vconcat([frame0, np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)])
    else:
        live_combined = np.zeros((960, 900, 3), dtype=np.uint8)
        live_combined[:] = (22, 24, 30)
        cv2.putText(live_combined, "NO CAMERA DETECTED", (210, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_RED, 2, cv2.LINE_AA)

    canvas = np.zeros((1200, 1920, 3), dtype=np.uint8)
    canvas[:] = BG_COLOR
    key_pressed = cv2.waitKey(1) & 0xFF

    if time.time() - last_sensor_fetch > 0.8:
        raw_fluid_pct, raw_flow = fetch_real_sensors()
        sanitizer_level_val = min(1.0, max(0.0, raw_fluid_pct / 100.0))
        
        sensor_history_fluid.pop(0)
        sensor_history_fluid.append(raw_fluid_pct)
        sensor_history_flow.pop(0)
        sensor_history_flow.append(raw_flow)
            
        last_sensor_fetch = time.time()
    else:
        sanitizer_level_val = sensor_history_fluid[-1] / 100.0 if sensor_history_fluid else 0.8

    # Connection status banner string
    conn_status = "ESP32: CONNECTED" if (esp_serial and esp_serial.is_open) else "ESP32: DISCONNECTED (OFFLINE MODE)"
    conn_color = COLOR_GREEN if (esp_serial and esp_serial.is_open) else COLOR_RED

    # ==========================================
    # VIEW MODE: INITIAL ADMIN SETUP
    # ==========================================
    if ui_view == "ADMIN_INITIAL_SETUP":
        cv2.putText(canvas, "INITIAL SYSTEM SECURITY SETUP", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (650, 240), (1270, 850), PANEL_BG, -1)
        cv2.rectangle(canvas, (650, 240), (1270, 850), PANEL_BORDER, 1)

        cv2.putText(canvas, "Welcome Admin! First-time setup required.", (700, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Default 6-Digit PIN: 123456", (700, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_CYAN, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Security Challenge Configured:", (700, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "- Favorite Color: BLUE", (720, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, "- Mother's Maiden Name: SMITH", (720, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (800, 700), (1120, 770), COLOR_GREEN, -1)
        cv2.putText(canvas, "CONFIRM & PROCEED", (835, 744), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)

    # ==========================================
    # VIEW MODE: ADMIN PIN ENTRY (6 DIGITS)
    # ==========================================
    elif ui_view == "ADMIN_PIN":
        cv2.putText(canvas, "RESTRICTED ACCESS - ADMIN LOGIN", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (700, 260), (1220, 910), PANEL_BG, -1)
        cv2.rectangle(canvas, (700, 260), (1220, 910), PANEL_BORDER, 1)
        
        cv2.putText(canvas, "Enter 6-Digit Admin PIN", (775, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        masked_pin = "*" * len(admin_pin_input) if admin_pin_input != "ERR" else "INVALID PIN"
        cv2.rectangle(canvas, (780, 350), (1140, 410), BG_COLOR, -1)
        cv2.putText(canvas, masked_pin, (810, 392), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_CYAN if admin_pin_input != "ERR" else COLOR_RED, 2, cv2.LINE_AA)

        buttons = [
            ('1', 810, 470), ('2', 960, 470), ('3', 1110, 470),
            ('4', 810, 570), ('5', 960, 570), ('6', 1110, 570),
            ('7', 810, 670), ('8', 960, 670), ('9', 1110, 670),
            ('C', 810, 770), ('0', 960, 770), ('OK', 1110, 770)
        ]
        for btn, bx, by in buttons:
            cv2.rectangle(canvas, (bx - 50, by - 35), (bx + 50, by + 35), (45, 50, 65), -1)
            cv2.rectangle(canvas, (bx - 50, by - 35), (bx + 50, by + 35), PANEL_BORDER, 1)
            cv2.putText(canvas, btn, (bx - 18, by + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (780, 830), (1140, 885), (45, 50, 65), -1)
        cv2.rectangle(canvas, (780, 830), (1140, 885), COLOR_ORANGE, 1)
        cv2.putText(canvas, "Forgot PIN?", (875, 866), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "CANCEL", (1615, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2, cv2.LINE_AA)

    # ==========================================
    # VIEW MODE: FORGOT PIN RECOVERY CHALLENGE
    # ==========================================
    elif ui_view == "ADMIN_RECOVERY":
        cv2.putText(canvas, "SECURITY RECOVERY CHALLENGE", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (650, 300), (1270, 850), PANEL_BG, -1)
        cv2.rectangle(canvas, (650, 300), (1270, 850), PANEL_BORDER, 1)

        if recovery_step == 1:
            cv2.putText(canvas, "Question 1: What is your favorite color?", (700, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
            colors = [("RED", 750, 500), ("BLUE", 970, 500), ("GREEN", 750, 620), ("YELLOW", 970, 620)]
            for col, bx, by in colors:
                cv2.rectangle(canvas, (bx - 100, by - 40), (bx + 100, by + 40), (45, 50, 65), -1)
                cv2.rectangle(canvas, (bx - 100, by - 40), (bx + 100, by + 40), PANEL_BORDER, 1)
                cv2.putText(canvas, col, (bx - 45, by + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
        elif recovery_step == 2:
            cv2.putText(canvas, "Question 2: What is your mother's maiden name?", (680, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
            names = [("DAVIS", 750, 500), ("SMITH", 970, 500), ("JOHNSON", 750, 620), ("MILLER", 970, 620)]
            for nam, bx, by in names:
                cv2.rectangle(canvas, (bx - 100, by - 40), (bx + 100, by + 40), (45, 50, 65), -1)
                cv2.rectangle(canvas, (bx - 100, by - 40), (bx + 100, by + 40), PANEL_BORDER, 1)
                cv2.putText(canvas, nam, (bx - 45, by + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)

        if recovery_input == "WRONG ANSWER":
            cv2.putText(canvas, "Incorrect! Try again.", (850, 780), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_RED, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "BACK TO PIN", (1595, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2, cv2.LINE_AA)

    # ==========================================
    # VIEW MODE: ADMIN DASHBOARD (ANALYTICS & CHARTS)
    # ==========================================
    elif ui_view == "ADMIN_DASHBOARD":
        cv2.putText(canvas, "ADMINISTRATION & SENSOR ANALYTICS", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        cv2.rectangle(canvas, (40, 100), (340, 150), COLOR_ORANGE, -1)
        cv2.putText(canvas, "Telemetry & Charts", (80, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (360, 100), (660, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Detailed Time Logs", (400, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (680, 100), (980, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Manual Relay Controls", (705, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "USER VIEW", (1612, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (1765, 22), (1880, 72), (180, 40, 40), -1)
        cv2.putText(canvas, "EXIT [X]", (1782, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.line(canvas, (40, 170), (1880, 170), PANEL_BORDER, 1)

        total_granted = sum(1 for l in access_logs if l['status'] == 'GRANTED')
        total_denied = sum(1 for l in access_logs if l['status'] == 'DENIED')
        total_attempts = total_granted + total_denied
        avg_conf = np.mean(confidence_history) if confidence_history else 0.0

        cv2.rectangle(canvas, (40, 190), (600, 310), PANEL_BG, -1)
        cv2.putText(canvas, f"Access Granted: {total_granted}", (70, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_GREEN, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Access Denied: {total_denied}", (70, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_RED, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (630, 190), (1240, 310), PANEL_BG, -1)
        cv2.putText(canvas, f"Avg Confidence: {avg_conf:.1f}%", (660, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_CYAN, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Water Level: {sensor_history_fluid[-1]:.1f}%", (660, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WATER, 2, cv2.LINE_AA)

        # Line Graph 1: Water Level
        cv2.rectangle(canvas, (40, 340), (940, 720), PANEL_BG, -1)
        cv2.putText(canvas, "Water Level Sensor (UART) [%]", (75, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
        gx, gy, gw, gh = 80, 420, 820, 260
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (22, 24, 30), -1)
        
        pts_fluid = []
        num_pts_fluid = len(sensor_history_fluid)
        for i, val in enumerate(sensor_history_fluid):
            x = gx + int(i * (gw / max(1, num_pts_fluid - 1)))
            norm_val = max(0.0, min(100.0, float(val)))
            y = gy + gh - int((norm_val / 100.0) * gh)
            y_clamped = max(gy, min(gy + gh, y))
            pts_fluid.append((x, y_clamped))

        for i in range(len(pts_fluid) - 1):
            cv2.line(canvas, pts_fluid[i], pts_fluid[i+1], COLOR_WATER, 3, cv2.LINE_AA)

        # Line Graph 2: Speed
        cv2.rectangle(canvas, (980, 340), (1880, 720), PANEL_BG, -1)
        cv2.putText(canvas, "Detection Processing Speed (Seconds / Frame)", (1015, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)
        gx2, gy2, gw2, gh2 = 1020, 420, 820, 260
        cv2.rectangle(canvas, (gx2, gy2), (gx2 + gw2, gy2 + gh2), (22, 24, 30), -1)
        
        pts_speed = []
        num_pts_speed = len(speed_history)
        max_speed_scale = max(3.0, max(speed_history) if speed_history else 3.0)
        for i, val in enumerate(speed_history):
            x = gx2 + int(i * (gw2 / max(1, num_pts_speed - 1)))
            norm_val = max(0.0, float(val))
            y = gy2 + gh2 - int((norm_val / max_speed_scale) * gh2)
            y_clamped = max(gy2, min(gy2 + gh2, y))
            pts_speed.append((x, y_clamped))

        for i in range(len(pts_speed) - 1):
            cv2.line(canvas, pts_speed[i], pts_speed[i+1], COLOR_CYAN, 3, cv2.LINE_AA)

        # Bottom Section: Access Ratio & PDF Export Buttons
        cv2.rectangle(canvas, (40, 740), (1880, 1150), PANEL_BG, -1)
        cv2.rectangle(canvas, (40, 740), (1880, 1150), PANEL_BORDER, 1)
        cv2.putText(canvas, "Access Granted vs Denied Ratio", (75, 785), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_PRIMARY, 2, cv2.LINE_AA)

        cx, cy, radius = 220, 930, 110
        if total_attempts == 0:
            cv2.circle(canvas, (cx, cy), radius, COLOR_RED, -1)
        else:
            if total_granted == 0:
                cv2.circle(canvas, (cx, cy), radius, COLOR_RED, -1)
            elif total_denied == 0:
                cv2.circle(canvas, (cx, cy), radius, COLOR_GREEN, -1)
            else:
                cv2.circle(canvas, (cx, cy), radius, COLOR_RED, -1)
                granted_angle = int(360 * (total_granted / total_attempts))
                cv2.ellipse(canvas, (cx, cy), (radius, radius), 0, 0, granted_angle, COLOR_GREEN, -1)

        granted_pct = int((total_granted / total_attempts) * 100) if total_attempts > 0 else 0
        denied_pct = int((total_denied / total_attempts) * 100) if total_attempts > 0 else 100
        cv2.putText(canvas, f"Granted: {total_granted} ({granted_pct}%)", (370, 910), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_GREEN, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Denied: {total_denied} ({denied_pct}%)", (370, 970), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_RED, 2, cv2.LINE_AA)

        # Export Buttons
        btn_y = 900
        btn_w, btn_h = 240, 70
        
        dx1 = 1050
        cv2.rectangle(canvas, (dx1, btn_y), (dx1 + btn_w, btn_y + btn_h), (45, 50, 65), -1)
        cv2.rectangle(canvas, (dx1, btn_y), (dx1 + btn_w, btn_y + btn_h), PANEL_BORDER, 1)
        cv2.putText(canvas, "Export Daily Report", (dx1 + 22, btn_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)

        dx2 = 1320
        cv2.rectangle(canvas, (dx2, btn_y), (dx2 + btn_w, btn_y + btn_h), (45, 50, 65), -1)
        cv2.rectangle(canvas, (dx2, btn_y), (dx2 + btn_w, btn_y + btn_h), PANEL_BORDER, 1)
        cv2.putText(canvas, "Export Weekly Report", (dx2 + 18, btn_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)

        dx3 = 1590
        cv2.rectangle(canvas, (dx3, btn_y), (dx3 + btn_w, btn_y + btn_h), (45, 50, 65), -1)
        cv2.rectangle(canvas, (dx3, btn_y), (dx3 + btn_w, btn_y + btn_h), PANEL_BORDER, 1)
        cv2.putText(canvas, "Export Monthly Report", (dx3 + 12, btn_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)

    # ==========================================
    # VIEW MODE: ADMIN LOGS
    # ==========================================
    elif ui_view == "ADMIN_LOGS":
        cv2.putText(canvas, "ADMINISTRATION & SENSOR ANALYTICS", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        cv2.rectangle(canvas, (40, 100), (340, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Telemetry & Charts", (80, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (360, 100), (660, 150), COLOR_ORANGE, -1)
        cv2.putText(canvas, "Detailed Time Logs", (400, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (680, 100), (980, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Manual Relay Controls", (705, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "USER VIEW", (1612, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (1765, 22), (1880, 72), (180, 40, 40), -1)
        cv2.putText(canvas, "EXIT [X]", (1782, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.line(canvas, (40, 170), (1880, 170), PANEL_BORDER, 1)

        cv2.rectangle(canvas, (40, 190), (1880, 1150), PANEL_BG, -1)
        cv2.putText(canvas, "Detailed Access & Missing PPE Time Logs", (75, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "TIMESTAMP", (75, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "STATUS", (380, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "SPEED (s)", (560, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "SPECIFIC MISSING PPE / DETAILS", (780, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.line(canvas, (75, 310), (1840, 310), PANEL_BORDER, 1)

        y_offset = 350
        for log in reversed(access_logs[-10:]):
            status_col = COLOR_GREEN if log['status'] == 'GRANTED' else COLOR_RED
            missing_str = "None (All PPE Verified)" if not log['missing'] else ", ".join(log['missing'])
            cv2.putText(canvas, log['timestamp'], (75, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, log['status'], (380, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{log['speed']:.2f}s", (560, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_CYAN, 1, cv2.LINE_AA)
            cv2.putText(canvas, missing_str, (780, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_MUTED if not log['missing'] else COLOR_RED, 1, cv2.LINE_AA)
            y_offset += 55

    # ==========================================
    # VIEW MODE: ADMIN CONTROLS (WITH TOGGLE FEEDBACK)
    # ==========================================
    elif ui_view == "ADMIN_CONTROLS":
        cv2.putText(canvas, "ADMINISTRATION & SENSOR ANALYTICS", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        cv2.rectangle(canvas, (40, 100), (340, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Telemetry & Charts", (80, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (360, 100), (660, 150), PANEL_BG, -1)
        cv2.putText(canvas, "Detailed Time Logs", (400, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (680, 100), (980, 150), COLOR_ORANGE, -1)
        cv2.putText(canvas, "Manual Relay Controls", (705, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "USER VIEW", (1612, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (1765, 22), (1880, 72), (180, 40, 40), -1)
        cv2.putText(canvas, "EXIT [X]", (1782, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.line(canvas, (40, 170), (1880, 170), PANEL_BORDER, 1)

        cv2.rectangle(canvas, (40, 190), (1880, 1150), PANEL_BG, -1)
        cv2.putText(canvas, "Manual Relay & Device Control Panel (Click to Toggle ON/OFF)", (75, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        relays_to_control = [
            (21, "DC CH1: Vacant"), (19, "DC CH2: Solenoid Lock"),
            (18, "DC CH3: Ultrasonic Mist"), (32, "DC CH4: Ultrasonic Mist"),
            (33, "DC CH5: Ultrasonic Mist"), (25, "DC CH6: Ultrasonic Mist"),
            (26, "DC CH7: Red Light"), (27, "DC CH8: Green Light"),
            (15, "AC CH1: Blower"), (2, "AC CH2: Waterpump")
        ]
        
        rx, ry = 60, 280
        for idx, (pin, label) in enumerate(relays_to_control):
            bx = rx + (idx % 4) * 440
            by = ry + (idx // 4) * 120
            
            is_on = relay_states[pin]
            bg_box_color = (35, 65, 45) if is_on else (45, 50, 65)
            border_color = COLOR_GREEN if is_on else PANEL_BORDER
            
            cv2.rectangle(canvas, (bx, by), (bx + 400, by + 90), bg_box_color, -1)
            cv2.rectangle(canvas, (bx, by), (bx + 400, by + 90), border_color, 2 if is_on else 1)
            
            cv2.putText(canvas, label, (bx + 20, by + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_PRIMARY, 2, cv2.LINE_AA)
            status_display = "STATUS: ACTIVE [ON]" if is_on else "STATUS: STANDBY [OFF]"
            status_color_val = COLOR_GREEN if is_on else COLOR_RED
            cv2.putText(canvas, status_display, (bx + 20, by + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color_val, 2, cv2.LINE_AA)

        cv2.putText(canvas, "Recent Manual Action Logs:", (75, 840), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)
        mlog_y = 880
        for mlog in reversed(manual_logs[-5:]):
            cv2.putText(canvas, f"[{mlog['timestamp']}] {mlog['action']}", (100, mlog_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_MUTED, 1, cv2.LINE_AA)
            mlog_y += 35

    # ==========================================
    # VIEW MODE: REGULAR USER KIOSK VIEW
    # ==========================================
    else:
        if current_mode == "LIVE":
            frame_counter += 1
            if frame_counter % 3 == 0:
                for cam_frame in [frame0, frame1]:
                    if cam_frame is not None:
                        pose_results = pose_model(cam_frame, imgsz=256, verbose=False)
                        for r in pose_results:
                            if r.keypoints is not None and len(r.keypoints) > 0:
                                kp = r.keypoints.xy[0].cpu().numpy()
                                conf = r.keypoints.conf[0].cpu().numpy()
                                req_indices = [5, 6, 9, 10]
                                if all(conf[idx] > 0.30 for idx in req_indices):
                                    latest_keypoints = kp
                                    l_shoulder_y, r_shoulder_y = kp[5][1], kp[6][1]
                                    l_wrist_y, r_wrist_y = kp[9][1], kp[10][1]
                                    
                                    if (l_wrist_y < l_shoulder_y + 80) and (r_wrist_y < r_shoulder_y + 80):
                                        trigger_scanned = True

        if (trigger_scanned or key_pressed == ord(' ')) and current_mode == "LIVE":
            trigger_scanned = False
            current_mode = "COUNTDOWN"
            countdown_start_time = time.time()
            # Ensure both LEDs and solenoid lock are OFF during countdown/standby
            relay_states[26] = False
            relay_states[27] = False
            relay_states[19] = False
            send_esp_command("RELAY:26:OFF")
            send_esp_command("RELAY:27:OFF")
            send_esp_command("RELAY:19:OFF")

        cv2.putText(canvas, "PPE Monitoring and Sanitizing Booth", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, conn_status, (1220, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, conn_color, 2, cv2.LINE_AA)
        
        cv2.rectangle(canvas, (1580, 22), (1740, 72), PANEL_BG, -1)
        cv2.putText(canvas, "ADMIN", (1625, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ORANGE, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (1765, 22), (1880, 72), (180, 40, 40), -1)
        cv2.putText(canvas, "EXIT [X]", (1782, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.line(canvas, (40, 92), (1880, 92), PANEL_BORDER, 1)

        if current_mode in ["LIVE", "COUNTDOWN"]:
            display_cam_frame = live_combined.copy()

        canvas[120:1080, 40:940] = display_cam_frame
        cv2.rectangle(canvas, (38, 118), (942, 1082), PANEL_BORDER, 1)
        
        if current_mode == "COUNTDOWN":
            elapsed_countdown = time.time() - countdown_start_time
            remaining_sec = max(1, int(ceil(COUNTDOWN_DURATION - elapsed_countdown)))

            overlay = canvas.copy()
            cv2.circle(overlay, (490, 600), 90, (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
            cv2.circle(canvas, (490, 600), 90, COLOR_ORANGE, 4)
            cv2.putText(canvas, str(remaining_sec), (460, 640), cv2.FONT_HERSHEY_SIMPLEX, 3.5, TEXT_PRIMARY, 6, cv2.LINE_AA)

            if elapsed_countdown >= COUNTDOWN_DURATION:
                current_mode = "PROCESSING"
                inference_ready = False
                processing_start_time = time.time()
                threading.Thread(
                    target=process_snapshot, 
                    args=(live_combined.copy(),), 
                    daemon=True
                ).start()

        elif current_mode == "PROCESSING":
            cv2.rectangle(canvas, (295, 540), (685, 660), PANEL_BG, -1)
            cv2.rectangle(canvas, (295, 540), (685, 660), COLOR_ORANGE, 2)
            cv2.putText(canvas, "Analyzing PPE...", (335, 612), cv2.FONT_HERSHEY_SIMPLEX, 1.0, TEXT_PRIMARY, 2, cv2.LINE_AA)

            elapsed = time.time() - processing_start_time
            if inference_ready and elapsed >= min_processing_duration:
                play_sound(status_text == "ACCESS GRANTED")
                reset_time = time.time() + 10.0
                current_mode = "RESULT"

        elif current_mode == "RESULT":
            if time.time() > reset_time:
                send_esp_command("ALL_OFF")
                for pin in relay_states:
                    relay_states[pin] = False
                # Ensure LEDs and solenoid lock are reset to OFF for standby
                send_esp_command("RELAY:26:OFF")
                send_esp_command("RELAY:27:OFF")
                send_esp_command("RELAY:19:OFF")
                solenoid_off_time = 0
                current_mode = "LIVE"
                detected_list = []
                glove_count = 0
                continue

            time_left = max(0, int(ceil(reset_time - time.time())))
            cv2.putText(canvas, f"Resetting system feed in {time_left}s...", (65, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ORANGE, 2, cv2.LINE_AA)

        # Checklist Status Card
        cv2.rectangle(canvas, (980, 120), (1880, 790), PANEL_BG, -1)
        cv2.rectangle(canvas, (980, 120), (1880, 790), PANEL_BORDER, 1)
        cv2.putText(canvas, "PPE Compliance Checklist", (1020, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_PRIMARY, 2, cv2.LINE_AA)

        items_to_render = [
            ("Facemask", "facemask" in detected_list, "facemask"),
            ("Hairnet", "hairnet" in detected_list, "hairnet"),
            ("Lab Coat", "labcoat" in detected_list, "labcoat"),
            ("Shoe Cover", "shoe cover" in detected_list, "shoe cover")
        ]
        if glove_count == 0: items_to_render.insert(1, ("Gloves (2 pcs)", False, "gloves"))
        elif glove_count == 1: items_to_render.insert(1, ("Gloves (1/2 pcs)", False, "gloves"))
        else: items_to_render.insert(1, (f"Gloves ({glove_count} pcs)", True, "gloves"))

        y_start = 220
        for item in items_to_render:
            name, passed, icon_key = item[0], item[1], item[2]
            cv2.rectangle(canvas, (1020, y_start), (1840, y_start + 65), (24, 26, 33), -1)
            cv2.rectangle(canvas, (1020, y_start), (1840, y_start + 65), PANEL_BORDER, 1)
            if icon_key in icons and icons[icon_key] is not None:
                overlay_png(canvas, icons[icon_key], x=1045, y=y_start + 12, target_size=(40, 40))
            cv2.putText(canvas, name, (1110, y_start + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.75, TEXT_PRIMARY, 2, cv2.LINE_AA)

            if passed and current_mode == "RESULT":
                cv2.putText(canvas, "[ VERIFIED ]", (1610, y_start + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GREEN, 2, cv2.LINE_AA)
            elif not passed and current_mode == "RESULT":
                cv2.putText(canvas, "[ MISSING ]", (1610, y_start + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_RED, 2, cv2.LINE_AA)
            else:
                cv2.putText(canvas, "[ STANDBY ]", (1610, y_start + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_MUTED, 1, cv2.LINE_AA)
            y_start += 82

        # Water Level Card
        cv2.rectangle(canvas, (980, 820), (1880, 910), PANEL_BG, -1)
        cv2.rectangle(canvas, (980, 820), (1880, 910), PANEL_BORDER, 1)
        cv2.putText(canvas, "Water Level (UART Sensor)", (1020, 875), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_PRIMARY, 2, cv2.LINE_AA)
        
        bar_x, bar_y, bar_w, bar_h = 1380, 853, 350, 24
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (20, 22, 28), -1)
        fill_w = int(bar_w * sanitizer_level_val)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), COLOR_WATER, -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), PANEL_BORDER, 1)
        cv2.putText(canvas, f"{int(sanitizer_level_val * 100)}%", (bar_x + bar_w + 15, bar_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WATER, 2, cv2.LINE_AA)

        # Status Banner Card
        target_box = (980, 935, 1880, 1165)
        if current_mode == "RESULT":
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), status_color, -1)
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), PANEL_BORDER, 1)
            icon_key = "granted" if status_text == "ACCESS GRANTED" else "denied"
            if icon_key in icons and icons[icon_key] is not None:
                overlay_png(canvas, icons[icon_key], x=1020, y=1015, target_size=(90, 90))
            cv2.putText(canvas, status_text, (1140, 1072), cv2.FONT_HERSHEY_SIMPLEX, 1.4, TEXT_PRIMARY, 4, cv2.LINE_AA)
        elif current_mode in ["COUNTDOWN", "PROCESSING"]:
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), PANEL_BG, -1)
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), COLOR_ORANGE, 2)
            cv2.putText(canvas, "ANALYZING REQUIREMENTS...", (1060, 1060), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_ORANGE, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), PANEL_BG, -1)
            cv2.rectangle(canvas, (target_box[0], target_box[1]), (target_box[2], target_box[3]), PANEL_BORDER, 1)
            cv2.putText(canvas, "SYSTEM LOCK - STANDBY", (1160, 1060), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_MUTED, 2, cv2.LINE_AA)

    cv2.imshow(window_name, canvas)
    if key_pressed == ord('q'):
        break

if esp_serial and esp_serial.is_open:
    esp_serial.close()
stream0.release()
if stream1 is not None:
    stream1.release()
cv2.destroyAllWindows()
if audio_enabled:
    pygame.mixer.quit()