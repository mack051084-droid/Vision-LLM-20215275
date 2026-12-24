import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =============== 조정값 (환경에 따라 숫자만 변경) ===============
MIN_AREA = 300      # 공으로 인정할 최소 contour 면적 (작은 초록 노이즈 무시)
EDGE_OUT = 30       # 공이 사라진 위치가 가장자리에서 이 픽셀 이내면 "화면 밖"
EDGE_IN = 60        # 이 픽셀보다 안쪽으로 들어와야 "돌아옴" (경계에서 중복 카운팅 방지)
HAND_EDGE = 80      # 오른손용 가장자리 폭 (손은 반쯤 나가면 검출이 끊기므로 더 넓게)
MISS_FRAMES = 5     # 연속으로 이만큼 안 보여야 "화면 밖" 판정
TOUCH_FRAMES = 3    # 연속으로 이만큼 닿아야 오염 판정 (순간적인 오검출 무시)


# --------------- OpenCV Kalman Filter 설정 (object_tracking_cv.py와 동일) ---------------
# 상태 벡터: [x, y, vx, vy]
# 측정 벡터: [x, y]
def create_kalman():
    kalman = cv2.KalmanFilter(4, 2)
    kalman.transitionMatrix = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    kalman.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    kalman.processNoiseCov = np.array(
        [
            [1e-2, 0, 0, 0],
            [0, 1e-2, 0, 0],
            [0, 0, 5e-2, 0],
            [0, 0, 0, 5e-2],
        ],
        dtype=np.float32,
    )
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    kalman.errorCovPost = np.eye(4, dtype=np.float32)
    return kalman


# TODO: 처음 보이거나 화면 밖에서 돌아온 위치로 Kalman Filter 상태 초기화
def reset_kalman(kalman, point):
    kalman.statePost = np.array([[point[0]], [point[1]], [0.0], [0.0]], dtype=np.float32)
    kalman.errorCovPost = np.eye(4, dtype=np.float32)


# TODO: 측정값이 있으면 Prediction & Update, 없으면 (None) Prediction만 수행
def update_kalman(kalman, point):
    state = kalman.predict()
    if point is not None:
        z = np.array([[point[0]], [point[1]]], dtype=np.float32)
        state = kalman.correct(z)
    return int(state[0, 0]), int(state[1, 0])


# TODO: 두 점 사이의 거리 계산
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


# TODO: 점이 화면 가장자리에서 margin 이내이거나 화면 밖인지 확인
def near_edge(point, w, h, margin):
    return point[0] < margin or point[0] > w - margin or point[1] < margin or point[1] > h - margin


# TODO: 손의 landmark로 손 영역 binary mask 생성 (손바닥은 채우고, 손가락은 굵은 선)
def create_hand_mask(points, w, h):
    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(int(distance(points[0], points[9]) * 0.2), 3)
    palm = np.array([[points[i]] for i in (0, 1, 5, 9, 13, 17)], dtype=np.int32)
    cv2.drawContours(mask, [palm], -1, 255, thickness=cv2.FILLED)
    for c in connections:
        cv2.line(mask, points[c.start], points[c.end], 255, thickness)
    return mask


# TODO: 두 binary mask가 겹치는지 확인
def is_touching(mask1, mask2):
    return cv2.bitwise_and(mask1, mask2).max() > 0


# --------------- 초록 공 검출 설정 (object_detection.py와 동일) ---------------
# 초록 LAB lower/upper range
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

# Morphological operation용 타원형 kernel
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# --------------- MediaPipe 손 검출 설정 (handtest.py와 동일) ---------------
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
finger_tips = (4, 8, 12, 16, 20)

# 색상 (BGR)
GREEN, BLUE, RED, YELLOW = (0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255)

# --------------- 공 상태 변수 ---------------
ball_kalman = create_kalman()
ball_out = True         # 화면 밖 여부 (처음에는 아직 등장하지 않은 상태)
ball_pos = (0, 0)       # 공 위치 (보이면 측정값, 가려지면 Kalman 위치)
ball_miss = 0           # 연속으로 안 보인 프레임 수
radius = 0
grab_offset = None      # 가려진 순간의 손 중심 -> 공 방향 차이

# --------------- 오른손 상태 변수 ---------------
hand_kalman = create_kalman()
right_out = True
right_pos = (0, 0)
right_miss = 0

# --------------- 판정 변수 ---------------
tool_count = 0          # 사용도구
contam_count = 0        # 오염 판정 횟수
contaminated = False    # 현재 오염 상태
ball_back = False       # 오염 이후 공이 나갔다 돌아왔는지
right_back = False      # 오염 이후 오른손이 나갔다 돌아왔는지
touch_frames = 0        # 연속으로 닿은 프레임 수
hold = False            # 홀드/프리


# =============== 카메라 설정 (둘 중 하나만 사용) ===============
# [Jetson CSI 카메라] - 기본
#pipeline = (
    #"nvarguscamerasrc sensor-id=0 ! "
    #"video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    #"nvvidconv ! "
    #"video/x-raw, format=BGRx ! "
    #"videoconvert ! "
    #"video/x-raw, format=BGR ! "
    #"queue leaky=downstream max-size-buffers=1 ! "
    #"appsink drop=true max-buffers=1 sync=false"
#)
#cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
#FLIP = 0  # 상하 반전

# [Windows 웹캠] - 사용할 때 위 Jetson 부분을 주석 처리하고 아래 두 줄의 주석을 해제

pipeline = (
    "v4l2src device=/dev/video0 ! "
    "video/x-raw,format=YUY2,width=640,height=480,framerate=30/1 ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 "
    "max-size-bytes=0 max-size-time=0 ! "
    "appsink drop=true max-buffers=1 sync=false"
)
cap = cv2.VideoCapture(0)
FLIP = 1  # 좌우 반전


while True:
    start = time.time()
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, FLIP)
    h, w = frame.shape[:2]

    # =============== TODO: 1. 초록 공 검출 ===============
    # TODO: 가우시안 블러 적용 후 LAB 색공간으로 변환하여 binary mask 생성
    blr = cv2.GaussianBlur(frame, (11, 11), 0)
    lab = cv2.cvtColor(blr, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, green_lower, green_upper)

    # TODO: Morphological operation 적용 (Opening 2회, Dilation 2회)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # TODO: Binary mask로 contour 검출
    contour_lst, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    center = None  # 이번 프레임에서 검출된 공의 중심 (안 보이면 None)
    if len(contour_lst) > 0:
        # TODO: 가장 큰 contour 선택
        contour = max(contour_lst, key=cv2.contourArea)
        M = cv2.moments(contour)
        if cv2.contourArea(contour) >= MIN_AREA and M["m00"] != 0:
            # TODO: 무게중심 및 최소 외접원 반지름 산출
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
            _, new_radius = cv2.minEnclosingCircle(contour)

    # TODO: 화면 밖에 있던 공이 충분히 안쪽으로 들어오기 전까지는 검출 결과 무시
    if ball_out and center is not None and near_edge(center, w, h, EDGE_IN):
        center = None

    # =============== TODO: 2. 손 검출 ===============
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    # TODO: 반전된 화면을 기준으로 왼손과 오른손 정보 변경 (handtest.py와 동일)
    labels = ["Left" if hd[0].category_name == "Right" else "Right" for hd in result.handedness]
    hands = [[(int(p.x * w), int(p.y * h)) for p in hand] for hand in result.hand_landmarks]

    # TODO: 두 손이 같은 손으로 검출되면, 직전 오른손 위치에 가까운 손을 오른손으로 선택
    if len(hands) == 2 and labels[0] == labels[1] and not right_out:
        if distance(hands[0][9], right_pos) <= distance(hands[1][9], right_pos):
            labels = ["Right", "Left"]
        else:
            labels = ["Left", "Right"]

    right_hand, left_hand = None, None
    for label, points in zip(labels, hands):
        if label == "Right":
            right_hand = points
        else:
            left_hand = points

    # =============== TODO: 3. 오른손 추적 (화면 이탈 / 복귀) ===============
    if right_hand is not None:
        # TODO: 화면 밖에서 돌아온 오른손의 상태 초기화
        if right_out:
            right_out = False
            right_back = True
            reset_kalman(hand_kalman, right_hand[9])
        update_kalman(hand_kalman, right_hand[9])
        right_pos = right_hand[9]
        right_miss = 0
    elif not right_out:
        # TODO: 안 보이면 Prediction만 수행하여 화면 밖으로 나갔는지 확인
        right_pos = update_kalman(hand_kalman, None)
        right_miss += 1
        if right_miss >= MISS_FRAMES and near_edge(right_pos, w, h, HAND_EDGE):
            right_out = True

    # =============== TODO: 4. 공 추적 (화면 이탈 / 복귀 / 가려짐) ===============
    # TODO: 공이 보이면 측정값을 사용하여 Prediction & Update 수행
    if center is not None:
        # TODO: 공이 처음 등장하거나 화면 밖에서 돌아오면 사용도구 카운팅
        if ball_out:
            ball_out = False
            ball_back = True
            tool_count += 1
            radius = 0
            reset_kalman(ball_kalman, center)
        update_kalman(ball_kalman, center)
        ball_pos = center
        ball_miss = 0
        grab_offset = None
        # TODO: 쥐고 있을 때는 손가락에 일부 가려져 작아 보이므로 기존 반지름 유지
        radius = max(radius, int(new_radius)) if hold else int(new_radius)

    # TODO: 공이 가려지면 Prediction으로 위치 추정
    elif not ball_out:
        hand_point = None
        # TODO: 손에 쥔 채 가려지면 손의 움직임을 측정값으로 사용 (공이 손을 따라감)
        if hold and right_hand is not None:
            if grab_offset is None:
                grab_offset = (ball_pos[0] - right_pos[0], ball_pos[1] - right_pos[1])
            hand_point = (right_pos[0] + grab_offset[0], right_pos[1] + grab_offset[1])
        ball_pos = update_kalman(ball_kalman, hand_point)
        ball_miss += 1

        # TODO: 가장자리에서 사라졌거나, 공을 쥔 오른손이 나갔으면 화면 밖으로 판정
        if ball_miss >= MISS_FRAMES and (near_edge(ball_pos, w, h, EDGE_OUT) or (hold and right_out)):
            ball_out = True
            hold = False

    # =============== TODO: 5. 홀드 / 프리 판정 ===============
    ball_mask = np.zeros((h, w), dtype=np.uint8)
    if not ball_out:
        cv2.circle(ball_mask, ball_pos, radius, 255, -1)

    if not ball_out and right_hand is not None:
        if center is not None:
            # TODO: 공이 보이면 엄지 끝과 다른 손가락 끝이 모두 공 가까이에 있는지로 hold 판정
            reach = radius * 1.3 + distance(right_hand[0], right_hand[9]) * 0.15
            near_tips = [distance(right_hand[i], ball_pos) <= reach for i in finger_tips]
            hold = near_tips[0] and any(near_tips[1:])
        elif not hold:
            # TODO: 공이 가려지면 Kalman 위치가 오른손 영역과 겹치는지로 hold 판정
            hold = is_touching(create_hand_mask(right_hand, w, h), ball_mask)
    elif center is not None:
        # TODO: 공은 보이는데 오른손이 없으면 free로 변경
        hold = False

    # =============== TODO: 6. 오염 판정 ===============
    # TODO: 오른손과 공이 모두 화면 밖으로 나갔다 돌아오면 오염 해제
    if contaminated and right_back and ball_back:
        contaminated = False

    # TODO: 오른손 또는 공이 왼손에 닿았는지 확인
    touching = False
    if left_hand is not None:
        left_mask = create_hand_mask(left_hand, w, h)
        if right_hand is not None and is_touching(create_hand_mask(right_hand, w, h), left_mask):
            touching = True
        if not ball_out and is_touching(ball_mask, left_mask):
            touching = True
    touch_frames = touch_frames + 1 if touching else 0

    # TODO: 정상 상태에서 새로 닿은 순간에만 카운팅 (계속 닿아 있는 동안은 증가하지 않음)
    if touch_frames == TOUCH_FRAMES and not contaminated:
        contaminated = True
        contam_count += 1
        ball_back = False
        right_back = False

    # =============== TODO: 7. 화면 표시 ===============
    # TODO: 손의 landmark와 연결선 그리기 (오염되면 오른손만 붉은색)
    for label, points in zip(labels, hands):
        is_red = contaminated and label == "Right"
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], RED if is_red else GREEN, 2)
        for i, point in enumerate(points):
            color = RED if is_red or i in finger_tips else BLUE
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)

    # TODO: 공 테두리 그리기 (우선순위: 오염 빨강 > 가려짐 파랑 > 보임 초록)
    if not ball_out:
        if contaminated:
            ball_color = RED
        elif center is None:
            ball_color = BLUE
        else:
            ball_color = GREEN
        cv2.circle(frame, ball_pos, radius, ball_color, 3)

    # TODO: 화면 우측 상단에 사용도구, 오염 판정 횟수, 홀드/프리 표시
    texts = [
        (f"TOOLS: {tool_count}", YELLOW),
        (f"CONTAM: {contam_count}", RED if contaminated else YELLOW),
        ("HOLD" if hold else "FREE", YELLOW),
    ]
    for i, (text, color) in enumerate(texts):
        text_w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        cv2.putText(frame, text, (w - text_w - 20, 35 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Tool Check", frame)

    # TODO: while loop rate (FPS) 설정
    time.sleep(max(1. / 25 - (time.time() - start), 0))

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
