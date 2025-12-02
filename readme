# DeepCaro: Reinforcement Learning Agent for 8x8 Tic-Tac-Toe

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg) ![Status](https://img.shields.io/badge/Status-Research-yellow.svg)

[cite_start]**DeepCaro** là dự án nghiên cứu và phát triển tác nhân AI (Artificial Intelligence Agent) chơi cờ Caro (Tic-Tac-Toe mở rộng) trên bàn cờ kích thước **8x8**[cite: 8]. [cite_start]Dự án tập trung vào việc áp dụng và so sánh hiệu quả giữa hai phương pháp Học tăng cường (Reinforcement Learning) phổ biến: **Q-Learning kết hợp UCB** và **Deep Q-Network (DQN)**[cite: 9, 21].

[cite_start]Dự án này cũng bao gồm một giao diện đồ họa (GUI) cho phép người dùng thi đấu trực tiếp với Bot đã được huấn luyện.

## 🌟 Tính Năng Chính

* [cite_start]**Môi trường Caro 8x8:** Cài đặt logic game Caro mở rộng với kích thước bàn cờ lớn, thách thức khả năng tính toán của thuật toán[cite: 8, 14].
* **Đa dạng Thuật toán AI:**
    * [cite_start]**Q-Learning với UCB (Upper Confidence Bound):** Tối ưu hóa chiến lược "Khám phá và Khai thác" (Exploration vs. Exploitation) giúp Bot học nhanh hơn trong giai đoạn đầu[cite: 21].
    * [cite_start]**Deep Q-Network (DQN):** Sử dụng Mạng nơ-ron sâu (Deep Neural Network) với 3 lớp (Input, Hidden 128 units, Output) để xấp xỉ hàm giá trị Q, giải quyết vấn đề bùng nổ không gian trạng thái[cite: 73].
* **Cơ chế Huấn luyện Nâng cao:**
    * [cite_start]**Self-Play:** Bot tự thi đấu với chính mình qua hàng nghìn ván để tích lũy kinh nghiệm[cite: 8].
    * [cite_start]**Experience Replay:** Lưu trữ và lấy mẫu ngẫu nhiên các trải nghiệm quá khứ (lên tới 32.000 mẫu) để huấn luyện mạng DQN ổn định hơn[cite: 45, 128].
    * [cite_start]**Target Network:** Sử dụng mạng mục tiêu riêng biệt để tính toán loss, giúp quá trình hội tụ mượt mà hơn[cite: 46].
* [cite_start]**Giao diện Người dùng (GUI):** Xây dựng bằng `Tkinter`, cho phép chọn kích thước bàn cờ và thi đấu thực tế với AI.
* [cite_start]**Hệ thống Đánh giá:** Tự động lưu trữ lịch sử nước đi, tạo ảnh chụp bàn cờ và xuất báo cáo tỷ lệ thắng/thua ra file CSV.

## 🛠️ Công Nghệ Sử Dụng

* [cite_start]**Ngôn ngữ:** Python[cite: 118].
* [cite_start]**Deep Learning:** PyTorch (Xây dựng mô hình DQN và tối ưu hóa với Adam)[cite: 118].
* [cite_start]**Tính toán & Xử lý dữ liệu:** NumPy, Pandas[cite: 118].
* [cite_start]**Giao diện & Hình ảnh:** Tkinter, Matplotlib, Pillow, OpenCV[cite: 1, 120].
* [cite_start]**Quản lý dữ liệu:** Pickle, Gzip (Nén và lưu trữ mô hình/bộ nhớ)[cite: 1, 119].

## 🚀 Cài Đặt

1.  **Clone dự án:**
    ```bash
    git clone [https://github.com/username/DeepCaro.git](https://github.com/username/DeepCaro.git)
    cd DeepCaro
    ```

2.  **Cài đặt các thư viện phụ thuộc:**
    Dự án yêu cầu các thư viện được liệt kê trong `requirements.txt`.
    ```bash
    pip install -r requirements.txt
    ```

## 📖 Hướng Dẫn Sử Dụng

### 1. Huấn luyện Bot (Training)
Để bắt đầu quá trình huấn luyện AI (Self-play giữa Q-Learning Bot và DQN Bot):
Chạy các cell trong `move.ipynb` hoặc script huấn luyện tương ứng. Quá trình này sẽ:
* [cite_start]Khởi tạo `QLearningBotWithUCB` và `DQNBot`.
* [cite_start]Chạy vòng lặp huấn luyện (mặc định cấu hình thử nghiệm 32.000 ván)[cite: 123].
* [cite_start]Tự động lưu các file model (`.pth.gz`) và memory (`.pkl.gz`) sau mỗi chu kỳ.

### 2. Chơi với AI (Play Game)
Để mở giao diện đồ họa và đấu với Bot:
```python
# Chạy đoạn code khởi tạo GUI trong move.ipynb
if __name__ == "__main__":
    root = tk.Tk()
    game = CaroGame(root)
    game.run()
```

* Chọn kích thước bàn cờ (ví dụ: 8x8).
* Người chơi cầm quân **X**, Bot cầm quân **O**.

## 📊 Kết Quả Nghiên Cứu

[cite_start]Dựa trên quá trình huấn luyện và đánh giá trên bàn cờ 8x8 với cấu hình phần cứng Intel Core i9-13900H[cite: 114, 122]:

* [cite_start]**Q-Learning (UCB):** Thể hiện sự ổn định tốt hơn trong các thử nghiệm hiện tại[cite: 188].
* **DQN:** Mặc dù có kiến trúc tiên tiến, DQN cần thời gian huấn luyện lâu hơn và tinh chỉnh siêu tham số phức tạp hơn để vượt qua Q-Learning trên bàn cờ kích thước này. [cite_start]Tỷ lệ thắng của DQN hiện tại còn khiêm tốn so với Q-Learning trong kịch bản thử nghiệm[cite: 10, 188].
* [cite_start]**Thời gian huấn luyện:** ~2 giờ cho 32.000 ván đấu[cite: 123, 137].

## 👥 Tác Giả

* **Nguyen Quang Trung** - FPT University.
* **Tran Trung Duc** - FPT University.
