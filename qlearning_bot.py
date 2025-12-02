# qlearning_bot.py
import random
import math
import numpy as np
import pickle
import os
import gzip
import re
import torch

class QLearningBotWithUCB:
    def __init__(self,
                 board_size, 
                 gamma=0.95, 
                 alpha=0.1, 
                 epsilon_min=0.01, 
                 epsilon_decay_rate=0.995, 
                 c=1.0, c_min=0.1, 
                 experience_replay_size=20000, 
                 alpha_priority=0.6, 
                 beta_priority=0.4,
                 update_frequency=1000):
        self.board_size = board_size
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon_min = epsilon_min
        self.epsilon_decay_rate = epsilon_decay_rate
        self.c = c
        self.c_min = c_min
        self.experience_replay_size = experience_replay_size
        self.alpha_priority = alpha_priority
        self.beta_priority = beta_priority
        self.epsilon = 1.0
        self.is_updating_batch = False

        # Bộ nhớ trải nghiệm
        from collections import deque
        self.experience_replay = deque(maxlen=self.experience_replay_size)  
        self.priorities = []
        self.q_table = {}
        self.action_count = {}
        self.state_action_count = {}
        self.update_frequency = update_frequency

    def get_valid_moves(self, board):
        valid_moves = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if i < len(board) and j < len(board[i]):
                    if board[i][j] == " ":
                        valid_moves.append((i, j))
        return valid_moves

    def get_state_index(self, board):
        if isinstance(board, torch.Tensor):
            board = board.cpu().numpy()
        elif isinstance(board, list):
            board = np.array(board)
        return hash(board.tobytes()) % (self.board_size * self.board_size)

    def choose_action(self, board):
        valid_moves = self.get_valid_moves(board)
        if not valid_moves:
            print("🚨 Không còn ô trống nào để chọn!")
            return None

        board_numeric = self.encode_board_to_numeric(board)
        state_idx = self.get_state_index(board_numeric)

        if random.random() < self.epsilon:
            best_move = random.choice(valid_moves)
        else:
            best_move = self.ucb_strategy(board, valid_moves, state_idx)
        return best_move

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

    def ucb_strategy(self, board, valid_moves, state_idx):
        best_move = None
        max_ucb_value = -float('inf')

        for move in valid_moves:
            action_idx = move[0] * self.board_size + move[1]
            self.q_table.setdefault((state_idx, action_idx), 0)
            self.action_count.setdefault((state_idx, action_idx), 0)
            self.state_action_count.setdefault(state_idx, 0)

            q_value = self.q_table[(state_idx, action_idx)]
            n_value = self.action_count[(state_idx, action_idx)]

            if n_value == 0:
                ucb_value = float('inf')
            else:
                ucb_value = q_value + self.c * math.sqrt(math.log(self.state_action_count[state_idx] + 1) / (n_value + 1))

            if ucb_value > max_ucb_value:
                max_ucb_value = ucb_value
                best_move = move

        action_idx_best = best_move[0] * self.board_size + best_move[1]
        self.action_count[(state_idx, action_idx_best)] += 1
        self.state_action_count[state_idx] += 1
        self.c = max(self.c_min, self.c * 0.995)
        return best_move

    def update_q_values(self, state, action, reward, next_state, done):
        state_idx = self.get_state_index(state)
        action_idx = action[0] * self.board_size + action[1]

        if state_idx not in self.state_action_count:
            self.state_action_count[state_idx] = 0
        if (state_idx, action_idx) not in self.q_table:
            self.q_table[(state_idx, action_idx)] = 0

        if done:
            max_next_q_value = 0
        else:
            next_q_values = [self.q_table.get((self.get_state_index(next_state), a), 0) for a in range(self.board_size * self.board_size)]
            max_next_q_value = max(next_q_values)

        td_error = reward + self.gamma * max_next_q_value - self.q_table[(state_idx, action_idx)]
        self.q_table[(state_idx, action_idx)] += self.alpha * td_error
        
        self.experience_replay.append((state, action, reward, next_state, done))
        self.priorities.append(abs(td_error) + 1e-5)
        
        if len(self.experience_replay) > self.experience_replay_size:
            self.experience_replay.popleft()
            self.priorities.pop(0)

        self.state_action_count[state_idx] += 1

    def update_q_batch(self):
        if self.is_updating_batch:
            return
        self.is_updating_batch = True
        batch_size = 32
        if len(self.experience_replay) < batch_size:
            self.is_updating_batch = False
            return
            
        sample = random.sample(self.experience_replay, batch_size)
        for state, action, reward, next_state, done in sample:
            self.update_q_values(state, action, reward, next_state, done)
        self.is_updating_batch = False

    def experience_replay_update(self):
        if len(self.experience_replay) < 20000:
            return

        self.beta_priority = max(0.4, self.beta_priority * 0.995)
        priority_sum = sum(self.priorities)
        probabilities = [priority ** self.alpha_priority / priority_sum for priority in self.priorities]
        sample_indices = random.choices(range(len(self.experience_replay)), probabilities, k=32)

        for idx in sample_indices:
            state, action, reward, next_state, done = self.experience_replay[idx]
            self.update_q_values(state, action, reward, next_state, done)

    def check_winner(self, board, player):
        size = self.board_size
        win_length = 3 if size < 6 else 5
        
        # Ngang
        for row in range(size):
            for col in range(size - win_length + 1):
                if all(board[row][col + i] == player for i in range(win_length)):
                    return True
        # Dọc
        for col in range(size):
            for row in range(size - win_length + 1):
                if all(board[row + i][col] == player for i in range(win_length)):
                    return True
        # Chéo chính
        for row in range(size - win_length + 1):
            for col in range(size - win_length + 1):
                if all(board[row + i][col + i] == player for i in range(win_length)):
                    return True
        # Chéo phụ
        for row in range(size - win_length + 1):
            for col in range(win_length - 1, size):
                if all(board[row + i][col - i] == player for i in range(win_length)):
                    return True
        return False

    def check_draw(self, board):
        return not np.any(board == 0)

    def check_file_exists(self, filename):
        base_name, ext = os.path.splitext(filename)
        counter = 1
        new_filename = filename
        while os.path.exists(new_filename):
            new_filename = f"{base_name}({counter}){ext}"
            counter += 1
        return new_filename
    
    # --- Save Methods ---
    def save_q_table(self, filename=None):
        if filename is None:
            filename = f"bot_Q-learning_table_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.q_table, f)
            print(f"✅ Đã lưu bảng Q-learning vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu bảng Q-learning: {e}")

    def save_priorities(self, filename=None):
        if filename is None:
            filename = f"priorities_Q-learning_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.priorities, f)
            print(f"✅ Đã lưu độ ưu tiên các trải nghiệm vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu độ ưu tiên: {e}")

    def save_strategy(self, filename=None):
        if filename is None:
            filename = f"qlearning_strategy_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.q_table, f)
            print(f"✅ Đã lưu chiến lược Q-learning vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu chiến lược Q-learning: {e}")

    def save_experience_replay(self, filename=None):
        if filename is None:
            filename = f"experience_replay_Q-learning_{self.board_size}x{self.board_size}.pkl.gz"
        filename = self.check_file_exists(filename)
        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(self.experience_replay, f)
            print(f"✅ Đã lưu bộ nhớ trải nghiệm vào {filename}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu bộ nhớ trải nghiệm: {e}")

    # --- Load Methods ---
    def get_latest_file(self, pattern):
        pattern = pattern.rsplit('.', 1)[0]
        print(f"🔍 Tìm file phù hợp với: {pattern}")
        files = [f for f in os.listdir('.') if f.startswith(pattern)]
        print(f"📂 Các file phù hợp: {files}")
        if not files: return None
        max_number = -1
        selected_file = None
        for file in files:
            # Ưu tiên file có số version cao nhất, hoặc file gốc nếu chưa có version
            match = re.search(r'\((\d+)\)', file)
            if match:
                number = int(match.group(1))
                if number > max_number:
                    max_number = number
                    selected_file = file
            elif max_number == -1: # Nếu chưa tìm thấy file có số, tạm thời lấy file gốc
                 selected_file = file
        print(f"📂 File được chọn: {selected_file}")
        return selected_file

    def load_q_table(self, filename=None):
        if filename is None:
            filename_pattern = f"bot_Q-learning_table_{self.board_size}x{self.board_size}.pkl.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy file bảng Q-learning, cần huấn luyện mới.\n")
            return False
        try:
            with gzip.open(filename, 'rb') as f:
                self.q_table = pickle.load(f)
            print(f"✅ Đã tải bảng Q-learning từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải bảng Q-learning: {e}\n")
            return False

    def load_priorities(self, filename=None):
        if filename is None:
            filename_pattern = f"priorities_Q-learning_{self.board_size}x{self.board_size}.pkl.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy file độ ưu tiên, cần huấn luyện mới.\n")
            return False
        try:
            with gzip.open(filename, 'rb') as f:
                self.priorities = pickle.load(f)
            print(f"✅ Đã tải độ ưu tiên từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải độ ưu tiên: {e}\n")
            return False

    def load_strategy(self, filename=None):
        if filename is None:
            filename_pattern = f"qlearning_strategy_{self.board_size}x{self.board_size}.pkl.gz"
            filename = self.get_latest_file(filename_pattern)
        if filename is None or not os.path.exists(filename):
            print(f"❌ Không tìm thấy chiến lược, cần huấn luyện mới.\n")
            return False
        try:
            with gzip.open(filename, 'rb') as f:
                self.q_table = pickle.load(f)
            print(f"✅ Đã tải chiến lược Q-learning từ {filename}\n")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi tải chiến lược Q-learning: {e}\n")
            return False

    def load_experience_replay(self, filename=None):
        if filename is None:
            filename_pattern = f"experience_replay_Q-learning_{self.board_size}x{self.board_size}.pkl.gz"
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