"""Local, offline front end for an observable experiment loop."""
import os
import sys
import tempfile
import traceback
import tkinter as tk
from contextlib import nullcontext
from pathlib import Path
from tkinter import messagebox

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Lab, PERIOD
from scientist import LABELS
from surveyor import ROOT

BG, CARD, LINE = '#0a1421', '#122437', '#253b50'
TEXT, DIM = '#eef6ff', '#a5bad0'
MINT, BLUE, GOLD, ROSE = '#6ee5c2', '#7bbaff', '#ffc679', '#ff999e'
FONT = 'Microsoft YaHei UI'
STAGES = dict(survey='自由探索', isolate='隔离变量', fill='检验假说',
              audit='寻找反例', retest='重复核对')


def binary(x):
    return ''.join(str((x >> i) & 1) for i in range(12))


class Window:
    def __init__(self, root, lab):
        self.root, self.lab = root, lab
        self.running, self.job, self.speed = False, None, 1
        root.title('MUSE 6.0   /   发现实验室')
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.report_callback_exception = self.fail
        self.c = tk.Canvas(root, width=1060, height=602, bg=BG, highlightthickness=0)
        self.c.pack()
        row = tk.Frame(root, bg=BG, padx=16, pady=9)
        row.pack(fill='x')

        def button(text, fn, primary=False, side='left'):
            b = tk.Button(row, text=text, command=fn, relief='flat', bd=0, cursor='hand2',
                          fg=BG if primary else TEXT, bg=MINT if primary else LINE, activebackground=BLUE,
                          padx=14, pady=7, font=(FONT, 10))
            b.pack(side=side, padx=4)
            return b
        self.play = button('继续', self.toggle, True)
        button('单步', self.once)
        self.rate = button('速度  1×', self.accelerate)
        button('暗换规则', self.swap)
        self.mode = button('', self.change_mode)
        button('概念簿', self.inspect)
        button('保存退出', self.close, side='right')
        self.draw()

    def fail(self, t, e, tb):
        self.running = False
        (ROOT/'error.log').write_text(''.join(traceback.format_exception(t, e, tb)), encoding='utf8')
        messagebox.showerror('实验已暂停', str(e))

    def pause(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
        self.job = None
        self.running = False
        self.lab.save()
        self.draw()

    def toggle(self):
        if self.running:
            self.pause()
        else:
            self.running = True
            self.loop()

    def once(self):
        self.pause()
        self.lab.step()
        self.lab.save()
        self.draw()

    def loop(self):
        self.job = None
        if self.running:
            self.lab.step()
            self.draw()
            self.job = self.root.after(320 // self.speed, self.loop)

    def accelerate(self):
        self.speed = {1: 4, 4: 12, 12: 1}[self.speed]
        self.rate.config(text=f'速度  {self.speed}×')

    def change_mode(self):
        self.lab.automatic = not self.lab.automatic
        self.lab.save()
        self.draw()

    def swap(self):
        self.lab.replace()
        self.lab.save()
        self.draw()

    def close(self):
        self.pause()
        self.root.destroy()

    def inspect(self):
        self.pause()
        a = self.lab.agent
        win = tk.Toplevel(self.root)
        win.title('概念簿   /   条件与证据')
        area = tk.Text(win, width=82, height=29, padx=20, pady=16, bg=CARD, fg=TEXT,
                       relief='flat', font=(FONT, 11), wrap='word')
        area.pack()
        area.insert('end', '每个 K 编号代表一个可执行的二值函数。参数从左到右对应低位到高位。\n'
                    '输出串从输入编号 0 开始排列。组合式会调用更小的概念。\n\n')
        for name, item in a.library.records.items():
            k = item['k']
            expression = a.library.expression(name, list(LABELS[:k]))
            values = ''.join(str((item['bits'] >> i) & 1) for i in range(min(64, 1 << k)))
            area.insert('end', f'{name}    {k} 个输入    {expression}\n{values}'+('…' if k > 6 else '')+'\n\n')
        area.insert('end', '单开关反例    每一对仅改变指定开关，左边输出 0，右边输出 1。\n')
        for j, x, y in a.certificates:
            area.insert('end', f'{LABELS[j]}    {binary(x)}    →    {binary(y)}\n')
        area.config(state='disabled')

    def box(self, x, y, width, height, fill=CARD):
        self.c.create_rectangle(x, y, x+width, y+height, fill=fill, outline='')

    def text(self, x, y, value, color=TEXT, size=10, bold=False, anchor='w', mono=False):
        self.c.create_text(x, y, text=value, anchor=anchor, fill=color,
                           font=('Consolas' if mono else FONT, size, 'bold' if bold else 'normal'))

    def draw(self):
        self.c.delete('all')
        a = self.lab.agent
        auto = self.lab.automatic
        self.play.config(text='暂停' if self.running else '继续')
        self.mode.config(text='自动换规则  '+('开' if auto else '关'))
        self.text(22, 31, 'MUSE  /  6.0', MINT, 18, True, mono=True)
        self.text(226, 31, '发现实验室', TEXT, 15, True)
        self.text(1036, 30, ('运行中' if self.running else '暂停')+'     /     '+STAGES[a.phase],
                  MINT, 11, True, 'e')
        cards = [('实验总数', f'{a.clock:,}'), ('已验证开关', str(len(a.support))+' / 12'),
                 ('当前概念数', str(len(a.library.records))), ('检测到规则变化', str(a.drifts)),
                 ('本段实验', str(self.lab.elapsed)+(' / '+str(PERIOD) if auto else ''))]
        for j, (label, val) in enumerate(cards):
            x = 22 + j*205
            self.box(x, 63, 195, 68)
            self.text(x+14, 81, label, DIM, 9)
            self.text(x+14, 108, val, TEXT, 16, True, mono=True)

        self.box(22, 145, 561, 408)
        self.box(596, 145, 441, 408)
        self.text(39, 170, '01    实验记录', TEXT, 12, True)
        self.text(562, 170, '亮色表示开关已开启', DIM, 9, anchor='e')
        for i, label in enumerate(LABELS):
            self.text(152+i*23, 206, label, MINT if i in a.support else DIM, 11, True, 'center', True)
        for x, label in [(39, '编号'), (87, '动作'), (438, '预测'), (487, '实测'), (535, '结果')]:
            self.text(x, 206, label, DIM, 9)
        for n, event in enumerate(a.log[-11:]):
            y = 233 + n*29
            self.text(39, y, str(event['t'])[-5:], DIM, 10, mono=True)
            self.text(87, y, STAGES[event['action']], TEXT, 9)
            for i, ch in enumerate(binary(event['x'])):
                self.box(144+i*23, y-8, 16, 16, (MINT if i in a.support else BLUE) if ch=='1' else LINE)
            hit = event['predicted'] == event['observed']
            verdict = '变化' if event['drift'] else '证据' if event['evidence'] else '符合' if hit else '反例'
            self.text(452, y, str(event['predicted']), DIM, 11, True, 'center', True)
            self.text(501, y, str(event['observed']), TEXT, 11, True, 'center', True)
            self.text(535, y, verdict, ROSE if event['drift'] or not hit else MINT, 9)
        self.text(614, 170, '02    当前假说', TEXT, 12, True)
        title = ('持续检验中' if a.audits >= 6 else '待复核') if a.model else ('尝试复用' if a.matches else '尚未定型')
        self.text(1018, 170, title, GOLD, 10, True, 'e')
        expr = a.hypothesis()
        self.text(614, 209, expr if len(expr) <= 48 else expr[:45]+'...', MINT,
                  12 if len(expr)<39 else 10, True, mono=True)
        self.text(615, 246, f'已测组合  {len(a.table)} / {1 << len(a.support)}       连续复核通过  {a.audits}', DIM)
        self.box(614, 270, 405, 1, LINE)
        self.text(614, 294, '03    神经网络估计的开关影响', TEXT, 12, True)
        for i, label in enumerate(LABELS):
            x = 622+i*33
            self.box(x, 324, 19, 60, LINE)
            h = round(60*a.scores[i]) if len(a.obs) >= 24 else 0
            self.box(x, 384-h, 19, h, MINT if i in a.support else BLUE)
            self.text(x+9, 401, label, MINT if i in a.support else DIM, 11, True, 'center', True)
        self.text(615, 431, '绿色开关有直接干预证据。柱高来自最初 24 次观察。', DIM, 9)
        self.box(614, 453, 405, 1, LINE)
        self.text(614, 478, '04    最近的单开关证据', TEXT, 12, True)
        if a.certificates:
            j, left, right = a.certificates[-1]
            self.text(615, 518, LABELS[j]+'    '+binary(left)+'  →  '+binary(right), GOLD, 12, True, mono=True)
        else:
            self.text(614, 518, '正在寻找只差一个开关、结果却相反的两次实验。', DIM, 9)
        self.text(22, 578, '试试“暗换规则”。只有相同输入得到不同读数，系统才会判定环境变化。实验采用无噪声模拟设备。', DIM, 10)


def main():
    test = '--test' in sys.argv
    root = tk.Tk()
    root.withdraw()
    with tempfile.TemporaryDirectory() if test else nullcontext(ROOT) as directory:
        folder = Path(directory)
        with (folder/'session.lock').open('a+b') as lock:
            try:
                if os.name == 'nt':
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                if test:
                    raise
                messagebox.showinfo('MUSE', '另一个实验窗口正在运行。')
                return
            f = folder/'lab-state.json'
            win = Window(root, Lab(f))
            if test:
                win.once()
                win.accelerate()
                win.change_mode()
                for _ in range(135):
                    win.lab.step()
                    win.draw()
                win.inspect()
                root.update_idletasks()
                win.swap()
                win.toggle()
                win.close()
                assert Lab(f).agent.clock == 137
                print('Desktop test passed')
            else:
                root.deiconify()
                win.toggle()
                root.mainloop()


if __name__ == '__main__':
    main()
