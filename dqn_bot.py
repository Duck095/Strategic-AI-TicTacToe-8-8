# dqn_bot.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import pickle
import gzip
import re
from collections import deque

class ConvDQN(nn.Module):
    def __init__(self, board_size, output_dim):
        super(ConvDQN, self).__init__()
        self.board_size = board_size
        
        # Input: (Batch_Size, 3, Board_Size, Board_Size)
        # 3 Channels: [Quân Bot, Quân Địch, Ô Trống/Chỉ dẫn]
        
        # Layer 1: Phát hiện các đặc trưng cơ bản (ví dụ: 2 quân liền nhau)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Layer 2: Phát hiện đặc trưng phức tạp hơn (ví dụ: chặn hàng 3)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        # Layer 3: Tổng hợp
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # Fully Connected Layers
        # Kích thước sau khi flatten: 64 * board_size * board_size
        self.fc1 = nn.Linear(64 * board_size * board_size, 256)
        self.fc2 = nn.Linear(256, output_dim) # Output: Q-values cho từng ô trên bàn cờ

    def forward(self, x):
        # x shape: (batch, 3, size, size)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        
        x = x.view(x.size(0), -1) # Flatten: Duỗi phẳng để đưa vào Linear
        
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

class DQNBot:
    def __init__(self,
                 board_size, 
                 gamma=0.95, 
                 alpha=0.0005, # Giảm learning rate một chút cho CNN
                 epsilon=1.0, 
                 epsilon_min=0.01, 
                 epsilon_decay=0.995, 
                 MEMORY_SIZE=20000,
                 BATCH_SIZE=64, # Tăng Batch size để học ổn định hơn
                 TARGET_UPDATE=200, 
                 temperature=1.0):
        self.board_size = board_size
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.temperature = temperature
        
        # --- SỬ DỤNG MÔ HÌNH MỚI ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Bot DQN đang chạy trên: {self.device}")

        self.model = ConvDQN(board_size, board_size * board_size).to(self.device)
        self.target_model = ConvDQN(board_size, board_size * board_size).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=alpha)
        
        self.MEMORY_SIZE = MEMORY_SIZE
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.batch_size = BATCH_SIZE
        self.update_count = 0
        self.target_update_interval = TARGET_UPDATE
        
        self.experience_replay = deque(maxlen=MEMORY_SIZE)
        self.priorities = deque(maxlen=MEMORY_SIZE) # Dùng deque cho đồng bộ
        self.state_action_count = {} 
        self.alpha_priority = 0.6
        self.beta_priority = 0.4

        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

    def get_valid_moves(self, board):
        valid_moves = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                # Xử lý cả trường hợp board là list hoặc numpy
                val = board[i][j]
                if val == 0 or val == " " or val == "0":
                    valid_moves.append((i, j))
        return valid_moves

    def encode_board(self, board):
        """
        Chuyển bàn cờ thành Tensor 3 kênh:
        Channel 0: Vị trí quân của Bot (giá trị 1)
        Channel 1: Vị trí quân của Địch (giá trị 2 hoặc -1)
        Channel 2: Ô trống (giá trị 0 hoặc " ")
        """
        # Chuyển về numpy array nếu là list
        if isinstance(board, list):
            board = np.array(board)
            
        # Chuẩn hóa input về dạng số (nếu đang là 'X', 'O')
        numeric_board = np.zeros((self.board_size, self.board_size), dtype=int)
        for r in range(self.board_size):
            for c in range(self.board_size):
                val = board[r][c]
                if val == 'X' or val == 1: numeric_board[r][c] = 1 # Bot giả sử là 1/X
                elif val == 'O' or val == 2 or val == -1: numeric_board[r][c] = -1 # Địch
                else: numeric_board[r][c] = 0

        # Tạo 3 channels
        state = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
        
        state[0] = (numeric_board == 1).astype(float)   # Kênh quân ta
        state[1] = (numeric_board == -1).astype(float)  # Kênh quân địch
        state[2] = (numeric_board == 0).astype(float)   # Kênh ô trống (hữu ích để mạng biết chỗ nào đi được)
        
        return state
        
    def get_state_index(self, board):
        if isinstance(board, torch.Tensor):
            board = board.cpu().numpy()
        elif isinstance(board, list):
            board = np.array(board)
        return hash(board.tobytes()) % (self.board_size * self.board_size)

    def boltzmann_exploration(self, q_values, valid_moves):
        valid_q_values = [q_values[0, move[0] * self.board_size + move[1]] for move in valid_moves]
        exp_q = torch.exp(torch.tensor(valid_q_values) / self.temperature)
        probs = exp_q / torch.sum(exp_q)
        action_idx = random.choices(valid_moves, weights=probs.tolist(), k=1)[0]
        return action_idx

    def choose_action(self, board):
        valid_moves = self.get_valid_moves(board)
        if not valid_moves: return None

        # Epsilon-Greedy
        if random.random() < self.epsilon:
            return random.choice(valid_moves)

        # Chuyển đổi board sang dạng CNN input
        state_encoded = self.encode_board(board)
        state_tensor = torch.FloatTensor(state_encoded).unsqueeze(0).to(self.device) # Add batch dim

        with torch.no_grad():
            q_values = self.model(state_tensor)

        # Masking: Gán giá trị Q cực thấp cho các ô không hợp lệ
        q_values_np = q_values.cpu().numpy()[0]
        full_mask = np.ones(self.board_size * self.board_size) * -1e9
        
        for r, c in valid_moves:
            idx = r * self.board_size + c
            full_mask[idx] = q_values_np[idx]

        best_action_idx = np.argmax(full_mask)
        return (best_action_idx // self.board_size, best_action_idx % self.board_size)

    def encode_board_to_numeric(self, board):
        board_numeric = np.zeros_like(board, dtype=np.float32)
        for i in range(self.board_size):
            for j in range(self.board_size):
                if board[i][j] == "X":
                    board_numeric[i][j] = 1
                elif board[i][j] == "O":
                    board_numeric[i][j] = -1
                elif board[i][j] == " ":
                    board_numeric[i][j] = 0
        return board_numeric

    def update_q_values(self, old_state, action, reward, new_state, done):
        # Lưu vào memory
        encoded_old = self.encode_board(old_state)
        encoded_new = self.encode_board(new_state)
        action_idx = action[0] * self.board_size + action[1]
        
        self.experience_replay.append((encoded_old, action_idx, reward, encoded_new, done))
        
        # Tính priority khởi điểm (tối đa để được ưu tiên học)
        max_p = max(self.priorities) if self.priorities else 1.0
        self.priorities.append(max_p)

        # Thực hiện training bước này luôn (hoặc gom batch)
        self._experience_replay_update()

        if done:
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

    def update_target_model(self):
        if self.update_count % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            print("✅ Cập nhật target model!")
        self.update_count += 1

    def _experience_replay_update(self):
        if len(self.experience_replay) < self.batch_size:
            return

        # Lấy mẫu (Simplified Priority Sampling)
        # Để đơn giản và nhanh, ở đây dùng random sample. 
        # Nếu muốn Priority chuẩn cần SegmentTree (khá phức tạp để implement trong 1 file).
        
        indices = np.random.choice(len(self.experience_replay), self.batch_size, replace=False)
        batch = [self.experience_replay[i] for i in indices]

        state_batch = torch.FloatTensor(np.array([x[0] for x in batch])).to(self.device)
        action_batch = torch.LongTensor([x[1] for x in batch]).unsqueeze(1).to(self.device)
        reward_batch = torch.FloatTensor([x[2] for x in batch]).unsqueeze(1).to(self.device)
        next_state_batch = torch.FloatTensor(np.array([x[3] for x in batch])).to(self.device)
        done_batch = torch.FloatTensor([x[4] for x in batch]).unsqueeze(1).to(self.device)

        # Tính Q hiện tại
        q_values = self.model(state_batch)
        q_value = q_values.gather(1, action_batch)

        # Tính Q mục tiêu (Target)
        with torch.no_grad():
            next_q_values = self.target_model(next_state_batch)
            max_next_q = next_q_values.max(1)[0].unsqueeze(1)
            expected_q = reward_batch + self.gamma * max_next_q * (1 - done_batch)

        loss = nn.MSELoss()(q_value, expected_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.update_count += 1
        if self.update_count % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            print("✅ Đã cập nhật Target Model")

    def check_winner(self, board, player):
        size = self.board_size
        win_length = 3 if size < 6 else 5
        # Logic check winner same as QLearningBot
        for row in range(size):
            for col in range(size - win_length + 1):
                if all(board[row][col + i] == player for i in range(win_length)): return True
        for col in range(size):
            for row in range(size - win_length + 1):
                if all(board[row + i][col] == player for i in range(win_length)): return True
        for row in range(size - win_length + 1):
            for col in range(size - win_length + 1):
                if all(board[row + i][col + i] == player for i in range(win_length)): return True
        for row in range(size - win_length + 1):
            for col in range(win_length - 1, size):
                if all(board[row + i][col - i] == player for i in range(win_length)): return True
        return False

    def check_draw(self, board):
        # Kiểm tra hòa (nếu dùng numpy thì np.all, list thì loop)
        if isinstance(board, list):
             return not any(" " in row or 0 in row for row in board)
        return not (board == 0).any()
            
    def check_file_exists(self, filename):
        base_name, ext = os.path.splitext(filename)
        counter = 1
        new_filename = filename
        while os.path.exists(new_filename):
            new_filename = f"{base_name}({counter}){ext}"
            counter += 1
        return new_filename

    def get_latest_file(self, pattern):
        pattern = pattern.rsplit('.', 1)[0]
        print(f"🔍 Tìm file phù hợp với: {pattern}")
        files = [f for f in os.listdir('.') if f.startswith(pattern)]
        print(f"📂 Các file phù hợp: {files}")
        if not files: return None
        max_number = -1
        selected_file = None
        for file in files:
            match = re.search(r'\((\d+)\)', file)
            if match:
                number = int(match.group(1))
                if number > max_number:
                    max_number = number
                    selected_file = file
            elif max_number == -1:
                 selected_file = file
        print(f"📂 File được chọn: {selected_file}")
        return selected_file

    def save_model(self, filename=None):
        if filename is None: filename = f"caro_CNN_DQN_{self.board_size}.pth"
        torch.save(self.model.state_dict(), filename)
        print(f"✅ Đã lưu model CNN vào {filename}")
    def save_experience_replay(self, filename=None):
        if filename is None:
            filename = f"experience_replay_DQN_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.experience_replay, f)
            print(f"✅ Đã lưu bộ nhớ trải nghiệm vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu bộ nhớ trải nghiệm: {e}")

    def save_priorities(self, filename=None):
        if filename is None:
            filename = f"priorities_DQN_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        if not self.priorities:
            print("⚠ Không có độ ưu tiên để lưu.")
            return
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.priorities, f)
            print(f"✅ Đã lưu độ ưu tiên các trải nghiệm vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu độ ưu tiên: {e}")

    def save_strategy(self, filename=None):
        if filename is None:
            filename = f"dqn_strategy_{self.board_size}x{self.board_size}.pth.gz"
        filename = self.check_file_exists(filename)
        try:
            torch.save(self.model.state_dict(), filename)
            print(f"✅ Đã lưu chiến lược DQN vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu chiến lược DQN: {e}")

    def load_strategy(self, filename=None):
        if filename is None:
            filename_pattern = f"dqn_strategy_{self.board_size}x{self.board_size}.pth.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy chiến lược, cần huấn luyện mới.\n")
            return False
        try:
            self.model.load_state_dict(torch.load(filename))
            self.target_model.load_state_dict(self.model.state_dict())
            self.model.eval()
            print(f"✅ Đã tải chiến lược DQN từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải chiến lược DQN: {e}\n")
            return False
        
    def load_model(self, filename=None):
        if filename is None: filename = f"caro_CNN_DQN_{self.board_size}.pth"
        if os.path.exists(filename):
            self.model.load_state_dict(torch.load(filename, map_location=self.device))
            self.target_model.load_state_dict(self.model.state_dict())
            print(f"✅ Đã load model CNN từ {filename}")
        else:
            print("⚠ Không tìm thấy file model, khởi tạo mới.")
            
    def load_experience_replay(self, filename=None):
        if filename is None:
            filename_pattern = f"experience_replay_DQN_{self.board_size}x{self.board_size}.pkl.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy bộ nhớ trải nghiệm {filename}, cần huấn luyện mới.\n")
            return False
        try:
            with gzip.open(filename, 'rb') as f:
                self.experience_replay = pickle.load(f)
            print(f"✅ Đã tải bộ nhớ trải nghiệm từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải bộ nhớ trải nghiệm: {e}\n")
            return False

    def load_priorities(self, filename=None):
        if filename is None:
            filename_pattern = f"priorities_DQN_{self.board_size}x{self.board_size}.pkl.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy độ ưu tiên {filename}, cần huấn luyện mới.\n")
            return False
        try:
            with gzip.open(filename, 'rb') as f:
                self.priorities = pickle.load(f)
            print(f"✅ Đã tải độ ưu tiên từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải độ ưu tiên: {e}\n")
            return False