# gui.py
import tkinter as tk
from qlearning_bot import QLearningBotWithUCB
# Nếu bạn muốn chơi với DQNBot, hãy import: from dqn_bot import DQNBot

class CaroGame:
    def __init__(self, root):
        self.root = root
        self.root.title("Caro AI Battle - Bot vs Player")
        
        # Cấu hình Bot tại đây
        self.bot = QLearningBotWithUCB(board_size=8) 
        self.bot.load_q_table() # Tải não bộ đã học
        
        self.board_size = None
        self.win_condition = None
        self.moves = []
        self.current_player = 'X'
        self.board = None
        self.game_over = False
        self.playing = False
        self.waiting_for_player = True
        
        self.init_menu()

    def init_menu(self):
        self.menu_frame = tk.Frame(self.root)
        self.menu_frame.pack()
        tk.Label(self.menu_frame, text="Chọn kích thước bàn cờ:").pack()

        for size in range(3, 21):
            win_condition = 3 if size <= 5 else 5
            tk.Button(self.menu_frame, text=f"{size}x{size} ({win_condition} quân thắng)", 
                      command=lambda s=size, w=win_condition: self.start_game(s, w)).pack()

    def start_game(self, size, win_condition):
        self.board_size = size
        self.win_condition = win_condition
        # Bàn cờ GUI dùng ký tự " " thay vì số 0
        self.board = [[" " for _ in range(size)] for _ in range(size)]
        self.game_over = False
        self.current_player = 'X'
        self.moves = []
        
        self.clear_menu()
        self.canvas = tk.Canvas(self.root, width=size * 40, height=size * 40, bg="white")
        self.canvas.pack()
        self.draw_board()

        self.root.after(100, self.play_game)

    def play_game(self):
        if self.game_over: return

        if self.check_winner(self.board, "O"):
            self.show_winner("Bot (O)")
            return
        if self.check_winner(self.board, "X"):
            self.show_winner("Người chơi (X)")
            return
        if self.is_draw():
            self.show_winner("Hòa")
            return

        if self.waiting_for_player:
            self.root.after(100, self.player_move)
        else:
            # Bot đi
            # Lưu ý: Bot của bạn thiết kế nhận mảng 2 chiều ký tự hoặc số
            # Hàm choose_action của QLearningBotWithUCB xử lý được list ký tự
            move = self.bot.choose_action(self.board)
            if move:
                self.make_move(move[0], move[1], self.current_player)
                self.waiting_for_player = True
                if not self.game_over:
                    self.current_player = "X" if self.current_player == "O" else "O"
                    self.root.after(500, self.play_game)

    def player_move(self):
        if self.game_over: return
        
        # Hàm xử lý click chuột
        def on_click(event):
            row = event.y // 40
            col = event.x // 40
            if self.is_valid_move((row, col)):
                self.make_move(row, col, "X")
                if not self.game_over:
                    self.waiting_for_player = False
                    self.current_player = "O"
                    self.root.after(500, self.play_game)
                self.canvas.unbind("<Button-1>")
            else:
                print("🚨 Nước đi không hợp lệ!")

        self.canvas.bind("<Button-1>", on_click)

    def reset_game(self):
        print(f"🔄 Đang reset game!")
        self.moves = []
        self.board = [[" " for _ in range(self.board_size)] for _ in range(self.board_size)]
        self.canvas.delete("all")
        self.draw_board()
        self.game_over = False
        self.current_player = "X"
        self.waiting_for_player = True

    def make_move(self, row, col, player):
        if self.board[row][col] == " " and not self.game_over:
            self.board[row][col] = player
            self.moves.append((row, col))
            self.draw_board()

    def check_winner(self, board, player):
        size = self.board_size
        win_length = 3 if size < 6 else 5
        # Kiểm tra hàng ngang
        for row in range(size):
            for col in range(size - win_length + 1):
                if all(board[row][col + i] == player for i in range(win_length)): return True
        # Kiểm tra cột dọc
        for col in range(size):
            for row in range(size - win_length + 1):
                if all(board[row + i][col] == player for i in range(win_length)): return True
        # Chéo chính
        for row in range(size - win_length + 1):
            for col in range(size - win_length + 1):
                if all(board[row + i][col + i] == player for i in range(win_length)): return True
        # Chéo phụ
        for row in range(size - win_length + 1):
            for col in range(win_length - 1, size):
                if all(board[row + i][col - i] == player for i in range(win_length)): return True
        return False

    def is_draw(self):
        for row in self.board:
            if " " in row: return False
        return True

    def draw_board(self):
        self.canvas.delete("all")
        for i in range(self.board_size):
            for j in range(self.board_size):
                x1, y1 = j * 40, i * 40
                x2, y2 = x1 + 40, y1 + 40
                self.canvas.create_rectangle(x1, y1, x2, y2, outline="black")
                if self.board[i][j] != " ":
                    self.canvas.create_text(x1 + 20, y1 + 20, text=self.board[i][j], font=("Arial", 24))

    def show_winner(self, winner):
        winner_text = f"{winner} thắng!" if winner != "Hòa" else "Trận đấu hòa!"
        self.canvas.create_text(self.board_size * 20, self.board_size * 20, text=winner_text, font=("Arial", 24), fill="blue")
        self.game_over = True
        self.root.after(2000, self.reset_game)

    def clear_menu(self):
        for widget in self.menu_frame.winfo_children():
            widget.destroy()

    def is_valid_move(self, move):
        row, col = move
        if not (0 <= row < self.board_size and 0 <= col < self.board_size): return False
        if self.board[row][col] != " ": return False
        return True

    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    game = CaroGame(root)
    game.run()