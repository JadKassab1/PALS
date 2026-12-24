import cv2
from ultralytics import YOLO
import numpy as np
import json
import easyocr
import serial
import time
from pathlib import Path
from datetime import datetime

PLATE_CAMERA = 1
PARKING_CAMERA = 0

ARDUINO_PORT = "/dev/cu.usbmodem1201"
PRINTER_PORT = "/dev/cu.usbserial-130"

BAUD_RATE = 9600
NUMBER_OF_SPOTS = 5
RESERVATION_TIMEOUT = 120

save_file = Path(__file__).with_name("parking_polygons.json")


def print_ticket(plate, spot):

    entry_time = datetime.now().strftime("%d/%m/%Y - %H:%M")

    ticket = (
        "\n"
        "           PALS\n"
        "    SMART PARKING SYSTEM\n"
        "--------------------------------\n"
        "         PARKING TICKET\n"
        "--------------------------------\n"
        f"License Plate: {plate}\n"
        f"Entry: {entry_time}\n"
        "--------------------------------\n"
        "     ASSIGNED PARKING SPOT\n"
        f"              {spot}\n"
        "--------------------------------\n"
        "    Please keep this ticket.\n"
        "   Thank you for using PALS!\n"
        "\n\n\n"
    )

    try:
        with serial.Serial(
            PRINTER_PORT, BAUD_RATE,
            timeout=2, write_timeout=3
        ) as printer:

            time.sleep(1)
            printer.write(b"\x1b\x40")

            for line in ticket.splitlines():
                printer.write((line + "\r\n").encode("ascii"))
                printer.flush()
                time.sleep(0.1)

            time.sleep(0.5)
            printer.flush()

        print("Ticket sent successfully!")
        return True

    except (serial.SerialException, OSError) as error:
        print("Printer failed:", error)
        return False


def select_spots(frame):
    new_spots = []
    cv2.destroyAllWindows()

    for i in range(1, NUMBER_OF_SPOTS + 1):
        points = []
        window = f"Select A{i} - Click four corners"

        def mouse_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(points) < 4:
                    points.append([x, y])

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, mouse_click)

        while True:
            preview = frame.copy()

            for polygon in new_spots:
                cv2.polylines(
                    preview,
                    [np.array(polygon, dtype=np.int32)],
                    True, (0, 255, 0), 2
                )

            for point in points:
                cv2.circle(
                    preview, tuple(point),
                    5, (255, 0, 0), -1
                )

            if len(points) > 1:
                cv2.polylines(
                    preview,
                    [np.array(points, dtype=np.int32)],
                    len(points) == 4,
                    (255, 0, 0), 2
                )

            cv2.imshow(window, preview)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("r"):
                points.clear()

            if key == 27:
                cv2.destroyAllWindows()
                return None

            if key in (10, 13) and len(points) == 4:
                polygon = np.array(points, dtype=np.int32)

                if cv2.isContourConvex(polygon) and cv2.contourArea(polygon) > 10:
                    new_spots.append(points.copy())
                    break

                print("Invalid shape. Select corners in order.")
                points.clear()

        cv2.destroyAllWindows()

    with open(save_file, "w") as f:
        json.dump(new_spots, f)

    return new_spots


print("Loading YOLO...")
model = YOLO("yolov8n.pt")

print("Loading license plate recognition...")
reader = easyocr.Reader(["en"], gpu=False)

print("Connecting cameras...")

camera = cv2.VideoCapture(PARKING_CAMERA)
plate_camera = cv2.VideoCapture(PLATE_CAMERA)

arduino = None

try:

    if not camera.isOpened() or not plate_camera.isOpened():
        raise SystemExit("Camera connection failed!")

    print("Connecting Arduino...")

    arduino = serial.Serial(
        ARDUINO_PORT, BAUD_RATE, timeout=0.1
    )

    time.sleep(2)
    arduino.reset_input_buffer()

    for _ in range(30):
        ret, frame = camera.read()
        plate_camera.read()

    if not ret:
        raise SystemExit("Camera capture failed!")

    if save_file.exists():
        with open(save_file, "r") as f:
            spots = json.load(f)
    else:
        spots = None

    if spots is None or len(spots) != NUMBER_OF_SPOTS:
        spots = select_spots(frame)

        if spots is None:
            raise SystemExit("Selection cancelled!")

    reserved = {}

    print("------------------------------")
    print("PALS SYSTEM READY!")
    print("Physical button: Request entry")
    print("P: Manual ticket test")
    print("R: Reset parking rectangles")
    print("Q: Quit")
    print("------------------------------")

    while True:

        ret, frame = camera.read()
        plate_ret, plate_frame = plate_camera.read()

        if not ret:
            break

        clean_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        available = []

        results = model.predict(
            clean_frame,
            classes=[2],
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        car_centers = []

        for box in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            car_centers.append((cx, cy))

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 255), 2
            )

        for i, points in enumerate(spots):

            spot = i + 1
            polygon = np.array(points, dtype=np.int32)
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            region = gray[mask > 0]
            x, y, w, h = cv2.boundingRect(polygon)

            if region.size == 0:

                status = "Unknown"
                color = (0, 0, 255)

            elif any(
                cv2.pointPolygonTest(polygon, center, False) >= 0
                for center in car_centers
            ):

                reserved.pop(spot, None)
                status = "Occupied"
                color = (0, 0, 255)

            elif spot in reserved and time.monotonic() - reserved[spot] < RESERVATION_TIMEOUT:

                status = "Reserved"
                color = (0, 0, 255)

            else:

                if spot in reserved:
                    reserved.pop(spot, None)
                    print(f"A{spot} reservation expired!")
                available.append(spot)
                status = "Available"
                color = (0, 255, 0)

            cv2.polylines(
                frame, [polygon], True, color, 3
            )

            cv2.putText(
                frame,
                f"A{spot}: {status}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )

        cv2.imshow("PALS Parking Detection", frame)

        if plate_ret:
            cv2.imshow("PALS License Plate Camera", plate_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):

            new_spots = select_spots(clean_frame)

            if new_spots is not None:
                spots = new_spots
                reserved.clear()
                print("Parking rectangles reset!")
            else:
                print("Reset cancelled.")

            continue

        button_pressed = False

        if arduino.in_waiting:

            message = arduino.readline().decode(
                errors="replace"
            ).strip()

            if message:
                print("Arduino:", message)

            if message == "CAPTURE":
                button_pressed = True

        if button_pressed or key == ord("p"):

            print("Entry requested!")

            if not available:

                print("Parking Full! Access Denied.")

                if button_pressed:
                    arduino.write(b"PARKING_FULL\n")

                continue

            if not plate_ret:

                print("License plate camera failed!")

                if button_pressed:
                    arduino.write(b"PARKING_FULL\n")

                continue

            print("Reading license plate...")

            results = reader.readtext(
                plate_frame,
                detail=0,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            plate = "".join(results).strip()

            if not plate:

                print("No license plate detected!")

                if button_pressed:
                    arduino.write(b"PARKING_FULL\n")

                continue

            print("License Plate:", plate)

            assigned = max(available)
            reserved[assigned] = time.monotonic()

            print(f"A{assigned} reserved!")

            printed = print_ticket(
                plate, f"A{assigned}"
            )

            if printed:

                if button_pressed:
                    arduino.write(b"OPEN_GATE\n")
                    print("Gate opening command sent!")

            else:

                reserved.pop(assigned, None)

                if button_pressed:
                    arduino.write(b"PARKING_FULL\n")

                print("Ticket failed. Reservation cancelled.")

finally:

    camera.release()
    plate_camera.release()

    if arduino is not None:
        arduino.close()

    cv2.destroyAllWindows()
