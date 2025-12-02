# train.py
import random
import numpy as np
import pandas as pd
import os
import time
import gc
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

# Import hai bot từ file đã tách
from qlearning_bot import QLearningBotWithUCB
from dqn_bot import DQNBot

def check_file_exists(filename):
    base_name, ext = os.path.splitext(filename)
    counter = 1
    new_filename = filename
    while os.path.exists(new_filename):
        new_filename = f"{base_name}({counter}){ext}"
        counter += 1
    return new_filename

def play_game(bot1, bot2):
    board = [[0 for _ in range(bot1.board_size)] for _ in range(bot1.board_size)]
    moves = []
    done = False
    current_bot = bot1
    action_count = 0

    # print("💡 Bắt đầu ván đấu!") # Có thể uncomment để debug
    while not done:
        action = current_bot.choose_action(board)
        moves.append(action)
        board[action[0]][action[1]] = 1 if current_bot == bot1 else 2
        
        # Logic đơn giản: 1 là Bot1, 2 là Bot2
        player_check = 1 if current_bot == bot1 else 2
        
        if current_bot.check_winner(board, player_check):
            done = True
            reward = 1 if current_bot == bot1 else -1
        elif action_count >= bot1.board_size * bot1.board_size - 1:
            done = True
            reward = 0
        else:
            reward = 0

        state = board
        next_state = board # Trong Caro đơn giản, state cập nhật trực tiếp
        
        # Lưu ý: Hàm update_q_values của mỗi bot có signature hơi khác nhau trong code gốc
        # Bạn cần đảm bảo bot gọi đúng. Ở code gốc, bot1 và bot2 đều có method này.
        current_bot.update_q_values(state, action, reward, next_state, done)

        current_bot = bot2 if current_bot == bot1 else bot1
        action_count += 1

    winner = "Q-Learning" if reward == 1 else "DQN" if reward == -1 else "Hòa"
    return state, action, reward, next_state, done, moves, winner

def save_moves(bot1, bot2, moves, board, winner):
    file_path = f"caro_{bot1.board_size}x{bot1.board_size}_moves.csv"
    file_path = check_file_exists(file_path)
    
    if os.path.exists(file_path):
        try:
            df = pd.read_csv(file_path)
        except pd.errors.ParserError:
            columns = ["Trận đấu", "Kết quả", "Số lượt đi"]
            df = pd.DataFrame(columns=columns)
    else:
        columns = ["Trận đấu", "Kết quả", "Số lượt đi"]
        df = pd.DataFrame(columns=columns)

    match_number = len(df) + 1
    match_data = {"Trận đấu": match_number, "Kết quả": winner, "Số lượt đi": len(moves)}

    move_counter_bot1 = 0
    move_counter_bot2 = 1
    for i, move in enumerate(moves):
        if i % 2 == 0:
            move_counter_bot1 += 1
            match_data[f"Move_{move_counter_bot1}_Q-Learning_X"] = move
            move_counter_bot1 += 1
        else:
            move_counter_bot2 += 1
            match_data[f"Move_{move_counter_bot2}_DQN_O"] = move
            move_counter_bot2 += 1

    new_row = pd.DataFrame([match_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(file_path, mode='w', header=True, index=False)
    # print(f"📜 Dữ liệu nước đi đã được lưu vào {file_path}")

def save_evaluation_results(bot1, bot2, moves, board, winner):
    file_path = f"evaluation_results_{bot1.board_size}x{bot1.board_size}_moves.csv"
    if os.path.exists(file_path):
        try:
            df = pd.read_csv(file_path)
        except pd.errors.ParserError:
            columns = ["Trận đấu", "Kết quả", "Số lượt đi"]
            df = pd.DataFrame(columns=columns)
    else:
        columns = ["Trận đấu", "Kết quả", "Số lượt đi"]
        df = pd.DataFrame(columns=columns)

    match_number = len(df) + 1
    match_data = {"Trận đấu": match_number, "Kết quả": winner, "Số lượt đi": len(moves)}
    new_row = pd.DataFrame([match_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(file_path, mode='w', header=True, index=False)

def create_board_image(board_size, board, match_number, move_number):
    try:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xticks(np.arange(0, board_size, 1))
        ax.set_yticks(np.arange(0, board_size, 1))
        ax.set_xticklabels([])  
        ax.set_yticklabels([])
        ax.grid(True, which='both')

        for i in range(board_size):
            for j in range(board_size):
                if board[i, j] == 1:
                    ax.text(j, i, 'X', ha='center', va='center', fontsize=30, color='red')
                elif board[i, j] == 2:
                    ax.text(j, i, 'O', ha='center', va='center', fontsize=30, color='blue')

        img_byte_arr = BytesIO()
        plt.savefig(img_byte_arr, format='png', dpi=150)
        plt.close(fig)
        img_byte_arr.seek(0)
        img = Image.open(img_byte_arr)
        return img
    except Exception as e:
        print(f"❌ Lỗi khi tạo ảnh bàn cờ: {e}")
        return None

def create_match_image(image_array, image_save_path, match_number):
    if not os.path.exists(image_save_path):
        os.makedirs(image_save_path)
    valid_images = [img for img in image_array if img is not None]
    if not valid_images:
        print("❌ Không có ảnh hợp lệ để ghép!")
        return

    valid_images = [img.resize((img.width // 2, img.height // 2)) for img in valid_images]
    widths, heights = zip(*(i.size for i in valid_images))
    total_width = sum(widths)
    max_height = max(heights)
    new_image = Image.new('RGB', (total_width, max_height))

    x_offset = 0
    for image in valid_images:
        new_image.paste(image, (x_offset, 0))
        x_offset += image.width

    path_images = f"match_{match_number}_combined.jpg"
    combined_image_path = os.path.join(image_save_path, path_images)
    combined_image_path = check_file_exists(combined_image_path)
    try:
        new_image.save(combined_image_path, quality=95)
        print(f"✅ Đã tạo ảnh ghép cho ván {match_number} và lưu vào {combined_image_path}")
    except Exception as e:
        print(f"❌ Lỗi khi lưu ảnh ghép: {e}")

def evaluate(bot1, bot2, board_size, image_save_path, games):
    wins_bot1 = 0
    draws = 0
    losses_bot1 = 0
    total_moves = 0
    win_moves = 0
    game_times = []
    image_array = []
    start_time = time.time()

    for game in range(games):
        board = np.zeros((board_size, board_size), dtype=int)
        player = 1
        done = False
        move_count = 0
        moves = []

        while not done:
            move_count += 1
            # Bot 1
            action1 = bot1.choose_action(board)
            if action1 is None: break # Phòng trường hợp hết nước
            moves.append(action1)
            board[action1] = player
            
            if game == games - 1:
                img = create_board_image(board_size, board, game + 1, move_count)
                image_array.append(img)

            if bot1.check_winner(board, player):
                wins_bot1 += 1; reward = 1; done = True
            elif bot1.check_draw(board):
                draws += 1; reward = 0; done = True
            else:
                reward = 0

            if done: break

            # Bot 2
            action2 = bot2.choose_action(board)
            if action2 is None: break
            moves.append(action2)
            board[action2] = 3 - player
            
            if game == games - 1:
                img = create_board_image(board_size, board, game + 1, move_count)
                image_array.append(img)

            if bot2.check_winner(board, 3 - player):
                losses_bot1 += 1; reward = -1; done = True
            elif bot2.check_draw(board):
                draws += 1; reward = 0; done = True
            else:
                reward = 0
            
            # Logic đơn giản hóa: Bot1 luôn là X (player 1), Bot2 là O (player 2)
            # Hàm evaluate gốc hơi rối ở chỗ chuyển player = 3 - player nhưng action lại dùng biến riêng
            # Ở đây giữ nguyên logic luân phiên
            
        winner = "Q-Learning" if reward == 1 else "DQN" if reward == -1 else "Hòa"
        total_moves += move_count
        if reward == 1: win_moves += move_count
        
        create_match_image(image_array, image_save_path, game + 1)
        save_evaluation_results(bot1, bot2, moves, board, winner)
        image_array = []
        game_times.append(time.time() - start_time)

    win_rate = wins_bot1 / games
    draw_rate = draws / games
    loss_rate = losses_bot1 / games
    avg_moves = total_moves / games if games > 0 else 0
    avg_win_moves = win_moves / wins_bot1 if wins_bot1 > 0 else 0
    avg_game_time = sum(game_times) / games if games > 0 else 0

    print(f"Đánh giá cho bàn cờ {board_size}x{board_size}:")
    print(f"Tỷ lệ thắng Bot 1: {win_rate:.2f}")
    print(f"Tỷ lệ hòa: {draw_rate:.2f}")
    print(f"Tỷ lệ thua Bot 1: {loss_rate:.2f}")
    print("=" * 50)
    return win_rate, draw_rate, loss_rate, avg_moves, avg_win_moves, avg_game_time

def train_cycle(bot1, bot2, num_games):
    bot1Winner = 0; bot2Winner = 0; draw = 0
    for game in range(num_games):
        if (game+1) % 100 == 0:
            print(f"🌟 Đang chơi ván đấu {game + 1}/{num_games}")
        
        state, action, reward, next_state, done, moves, winner = play_game(bot1, bot2)

        if reward == 1: bot1Winner += 1
        elif reward == -1: bot2Winner += 1
        else: draw += 1
        
        save_moves(bot1, bot2, moves, state, winner)

    print(f"Kết quả chu kỳ: Bot1: {bot1Winner/num_games:.2f}, Bot2: {bot2Winner/num_games:.2f}, Hòa: {draw/num_games:.2f}")
    print("Giải phóng bộ nhớ...")
    gc.collect()

    bot1.save_q_table()
    bot2.save_model()
    bot1.save_experience_replay()
    bot2.save_experience_replay()
    bot1.save_priorities()
    bot2.save_priorities()
    bot1.save_strategy()
    bot2.save_strategy()

    evaluate(bot1, bot2, board_size=8, image_save_path="images", games=100)

def start_new_training_cycle(bot1, bot2):
    print("--- Load Data ---")
    bot1.load_q_table()
    bot2.load_model()
    bot1.load_experience_replay()
    bot2.load_experience_replay()
    bot1.load_priorities()
    bot2.load_priorities()
    bot1.load_strategy()
    bot2.load_strategy()
    
    train_cycle(bot1, bot2, num_games=3000)

if __name__ == "__main__":
    # Khởi tạo bot
    bot1 = QLearningBotWithUCB(board_size=8)
    bot2 = DQNBot(board_size=8)

    # Chạy huấn luyện
    # Lưu ý: Nếu chạy lần đầu chưa có file save, các hàm load sẽ báo lỗi nhưng vẫn tiếp tục được
    start_new_training_cycle(bot1, bot2)

    # Vòng lặp các chu kỳ tiếp theo
    for cycle in range(1, 11):
        print(f"Chu kỳ huấn luyện {cycle+1}")
        start_new_training_cycle(bot1, bot2)