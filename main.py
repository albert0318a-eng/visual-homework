import cv2
import numpy as np

# 1. 載入訓練的 xml 檔
cascade_path = 'cascade/cascade.xml'
motor_cascade = cv2.CascadeClassifier(cascade_path)

# 2. 載入攝影機
cap = cv2.VideoCapture(0)


# 3. 定義畫面上車格的固定座標
parking_spots = [
    (200, 800, 500, 400), 
    (800, 800, 500, 400), 
    (1400, 800, 500, 400)   
]

spot_status = [False] * len(parking_spots) 
# spot_timers: 每個車位的「耐心值」
spot_timers = [0] * len(parking_spots)     
# PATIENCE: 容忍幀數。連續幾幀沒看到機車才真正切換為空位
PATIENCE = 15
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    #避免陰影邊緣太銳利

    #加入高斯模糊讓細碎的陰影特徵消失
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 執行偵測
    motors = motor_cascade.detectMultiScale(gray, scaleFactor=1.01, minNeighbors=6, minSize=(400, 400))
    
    # 建立一個新陣列，只保留比例正確的機車
    valid_motors = []
    
    for (mx, my, mw, mh) in motors:
        aspect_ratio = mw / float(mh)
        
        
        # 設定：寬度/高度的比例必須在 0.5 到 1.5 之間才認它是機車
        if 0.5 < aspect_ratio < 1.5:
            valid_motors.append((mx, my, mw, mh))
            # 比例通過的才畫上藍框
            cv2.rectangle(frame, (mx, my), (mx+mw, my+mh), (255, 0, 0), 2)
            
    # 4. 狀態機核心邏輯
    for i, (px, py, pw, ph) in enumerate(parking_spots):
        spot_occupied_this_frame = False 
        
        # 檢查畫面上的機車，有沒有人的中心點踩在這個車格裡
        for (mx, my, mw, mh) in valid_motors:
            motor_center_x = mx + mw // 2
            
            # ：把 Y 座標改成藍框的底部 (約 90% 處，代表輪胎接地點)
            motor_bottom_y = my + int(mh * 0.9) 
            
            # 用新的底部座標來判定是否在框內
            if (px < motor_center_x < px + pw) and (py < motor_bottom_y < py + ph):
                spot_occupied_this_frame = True
                break
                
        # 根據這幀的檢查結果，更新計時器與狀態
        if spot_occupied_this_frame:
            # 狀況 A：模型有抓到機車
            spot_timers[i] = PATIENCE # 計時器直接充飽滿血
            spot_status[i] = True     # 維持佔用狀態
        else:
            # 狀況 B：模型「這瞬間」沒抓到機車
            if spot_timers[i] > 0:
                spot_timers[i] -= 1   # 耐心值扣血，但先不改變顯示狀態
            else:
                spot_status[i] = False # 耐心值被扣光了，確定機車真的變成空位
                
    # 5. 視覺化輸出
    empty_count = 0
    for i, (px, py, pw, ph) in enumerate(parking_spots):
        if spot_status[i]:
            cv2.rectangle(frame, (px, py), (px+pw, py+ph), (0, 0, 255), 3)
            cv2.putText(frame, "Occupied", (px, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.rectangle(frame, (px, py), (px+pw, py+ph), (0, 255, 0), 3)
            cv2.putText(frame, "Empty", (px, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            empty_count += 1
            
    cv2.putText(frame, f"Available Spots: {empty_count}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
    cv2.imshow('Smart Parking System', frame)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()