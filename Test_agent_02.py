import cv2
import numpy as np
import easyocr
import datetime
import os

print("正在加载 EasyOCR 模型...")
reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)


def find_unread_messages_and_extract_text(image_path, output_doc="unread_messages.txt"):
    print(f"正在分析图片: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ 无法读取图片文件: {image_path}")
        return

    img_height, img_width = img.shape[:2]

    # 提取红色红点掩膜
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 150, 150])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 150, 150])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    unread_found = False
    extracted_records = []

    # 🌟 新增：用于记录已经处理过的卡片 Y 坐标
    seen_y_coords = []

    print("\n=== 本地识别结果 ===")

    for contour in contours:
        area = cv2.contourArea(contour)

        if 20 < area < 800:
            x, y, w, h = cv2.boundingRect(contour)

            # 过滤掉最左侧导航栏
            if x < 100:
                continue

            # 🌟 新增：Y轴空间去重逻辑
            # 如果当前红点跟之前识别过的红点垂直距离小于 40 像素，认为是同一个，直接跳过
            is_duplicate = False
            for seen_y in seen_y_coords:
                if abs(y - seen_y) < 40:
                    is_duplicate = True
                    break

            if is_duplicate:
                continue

            # 将新的合法 Y 坐标加入记录
            seen_y_coords.append(y)

            # 限制裁切范围
            x_start = max(0, x - 50)
            x_end = min(img_width, x + 300)
            y_start = max(0, y - 20)
            y_end = min(img_height, y + 60)

            row_img = img[y_start:y_end, x_start:x_end]

            # 使用 EasyOCR 进行识别
            result = reader.readtext(row_img, detail=0)

            if result:
                unread_found = True
                full_text = " | ".join(result)
                print(f"🚨 发现未读消息！红点位置: (X:{x}, Y:{y})")
                print(f"   💬 提取内容: {full_text}\n")

                extracted_records.append(f"[红点 Y坐标:{y}] {full_text}")

                cv2.rectangle(img, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)

    if not unread_found:
        print("✨ 暂时没有发现符合条件的未读红点。")
    else:
        with open(output_doc, 'a', encoding='utf-8') as f:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"\n--- 扫描时间: {current_time} ---\n")

            for record in extracted_records:
                f.write(f"{record}\n")

        print(f"💾 提取成功！内容已追加保存至本地文档: 【{output_doc}】")

    cv2.imwrite("debug_result.png", img)
    print("✅ 处理完成，已保存 debug_result.png。")


def main():
    image_path = "your_screenshot.png"
    find_unread_messages_and_extract_text(image_path, "unread_messages.txt")


if __name__ == "__main__":
    main()