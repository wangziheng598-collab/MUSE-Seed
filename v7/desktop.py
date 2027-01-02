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
from lab import Lab, BUDGET
from matcher import ROOT

BG, CARD, LINE = '#0a1421', '#122437', '#253b50'
TEXT, DIM = '#eef6ff', '#a5bad0'
MINT, BLUE, GOLD, ROSE = '#6ee5c2', '#7bbaff', '#ffc679', '#ff999e'
FONT = 'Microsoft YaHei UI'
TOPIC = dict(analogy='验证类比', split='区分情境', audit='反驳测试')
IDS = 'ABCD'


def word(p):
    return ''.join('XYZ'[i] for i in p) or '•'


class Window:
    def __init__(self, root, lab):
        self.root, self.lab = root, lab
        self.running, self.job, self.speed = False, None, 1
        root.title('MUSE 7.0   /   跨环境研究台')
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
        button('下一组', lambda: self.swap(False))
        button('挑战例外', lambda: self.swap(True))
        button('查看概念与证据', self.inspect)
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
            delay = 3200 if len(self.lab.agent.log) == BUDGET else 415
            self.job = self.root.after(delay // self.speed, self.loop)

    def accelerate(self):
        self.speed = {1: 4, 4: 12, 12: 1}[self.speed]
        self.rate.config(text=f'速度  {self.speed}×')

    def swap(self, stress):
        self.lab.change(stress)
        self.draw()

    def close(self):
        self.pause()
        self.root.destroy()

    def inspect(self):
        self.pause()
        win = tk.Toplevel(self.root)
        win.title('概念与反例   /   研究手记')
        bar = tk.Scrollbar(win)
        bar.pack(side='right', fill='y')
        area = tk.Text(win, width=76, height=28, padx=20, pady=16, bg=CARD, fg=TEXT,
                       relief='flat', font=(FONT, 11), wrap='word', yscrollcommand=bar.set)
        area.pack()
        bar.config(command=area.yview)
        def line(text):
            area.insert('end', text+'\n')
        line('X、Y、Z 代表三个按钮。圆点代表直接读灯。每条探测序列产生一位角色编码。')
        line('模拟器公开按钮连接、指示灯和情境编号。每次实验只揭示一个状态的实际结果。')
        for i, t in enumerate(self.lab.agent.theories):
            a, m = t.alphabet, t.match
            line(f'\n设备 {IDS[i]}    →    参照 {m["source"]+1}      X Y Z    →    {word(m["buttons"])}')
            line('探测序列    '+'    '.join(map(word, a.words)))
            line('角色编码    '+'   '.join(a.codes))
            line('已推翻的角色类比    '+(', '.join(map(str, sorted(t.rejected))) or '暂无'))
            for c, old, new in t.revisions:
                line(f'修订    情境 {c} 的偏移从 {old} 改为 {new}')
            for bit, (name, args) in enumerate(t.programs):
                line(f'情境偏移第 {bit} 位    '+self.lab.library.expression(name, ['abc'[j] for j in args]))
        line('\n概念库    a、b、c 为情境编号从低到高的三位。新一轮会用旧概念给问题排序。')
        for name, item in self.lab.library.records.items():
            line(f'{name}    '+self.lab.library.expression(name, list('abc')[:item['k']]))
        line('\n本轮预测失败记录')
        for e in self.lab.agent.log:
            if e['surprise']:
                line(f'#{e["step"]}    设备 {IDS[e["device"]]}    角色 {e["role"]}    情境 {e["mark"]}    预测 {e["predicted"]}    实际 {e["observed"]}')
        area.config(state='disabled')

    def box(self, x, y, width, height, fill=CARD):
        self.c.create_rectangle(x, y, x+width, y+height, fill=fill, outline='')

    def text(self, x, y, value, color=TEXT, size=10, bold=False, anchor='w', mono=False):
        self.c.create_text(x, y, text=value, anchor=anchor, fill=color,
                           font=('Consolas' if mono else FONT, size, 'bold' if bold else 'normal'))

    def draw(self):
        self.c.delete('all')
        self.play.config(text='暂停' if self.running else '继续')
        a = self.lab.agent
        done = len(a.log) == BUDGET
        if not done:
            a.propose()
            focus, (gain, topic, r, c) = a.pending
        else:
            e = a.log[-1]
            focus, r, c = e['device'], e['role'], e['mark']
        t = a.theories[focus]
        col = [MINT, BLUE, GOLD, '#c4a6fe']
        self.text(22, 31, 'MUSE  /  7.0', MINT, 18, True, mono=True)
        self.text(220, 31, '跨环境研究台', TEXT, 15, True)
        status = '例外挑战' if self.lab.stress else '标准环境'
        self.text(1036, 30, f'第 {self.lab.round} 组     /     {status}     /     '+('运行中' if self.running else '已暂停'), DIM, 11, anchor='e')
        for j, (name, val) in enumerate([('本轮读数', f'{len(a.log)} / {BUDGET}'),
                ('状态压缩为角色', f'{len(t.alphabet.roles)} → {t.n}'),
                ('推翻的角色类比', sum(len(u.rejected) for u in a.theories)),
                ('修订情境规则', sum(len(u.revisions) for u in a.theories)),
                ('概念库', len(a.library.records))]):
            x = 22+j*205
            self.box(x, 61, 195, 65)
            self.text(x+14, 80, name, DIM, 9)
            self.text(x+14, 105, str(val), TEXT, 15, True, mono=True)

        self.box(22, 140, 462, 212)
        self.text(40, 165, '01    研究预算分配', TEXT, 12, True)
        self.text(465, 165, '四台设备共享 96 次读数', DIM, 9, anchor='e')
        for i, u in enumerate(a.theories):
            y = 205+i*38
            self.text(42, y, f'{IDS[i]}', col[i], 13, True, mono=True)
            self.text(83, y, f'参照 {u.match["source"]+1}', DIM)
            self.box(150, y-5, 185, 10, LINE)
            self.box(150, y-5, int(185*len(u.facts)/max(24,max(len(t.facts) for t in a.theories))), 10, col[i])
            self.text(371, y, f'{len(u.facts):02}', TEXT, 11, True, 'e', True)
            self.text(465, y, '本轮结束' if done else ('下一项' if focus == i else '等待'), col[i] if focus == i else DIM, 9, True, 'e')

        self.box(498, 140, 539, 212)
        self.text(516, 165, f'02    设备 {IDS[focus]} 的内部表征', TEXT, 12, True)
        self.text(1018, 165, f'按钮  XYZ  →  {word(t.match["buttons"])}', BLUE, 10, True, 'e')
        self.text(517, 207, '探测序列', DIM)
        self.text(517, 251, f'角色 {r:02}', DIM)
        gap = min(59, 399//len(t.alphabet.words))
        for j, w in enumerate(t.alphabet.words):
            x = 613+j*gap
            self.box(x, 191, gap-6, 32, LINE)
            self.text(x+(gap-6)/2, 207, word(w), TEXT, 10, True, 'center', True)
            bit = t.alphabet.codes[r][j]
            self.text(x+(gap-6)/2, 251, bit, MINT if bit=='1' else DIM, 14, True, 'center', True)
        self.text(517, 295, '情境偏移', DIM)
        for j in range(8):
            x = 613+j*49
            self.box(x, 278, 42, 32, BG)
            self.text(x+21, 294, str(t.shifts.get(j,'?')), GOLD if t.shifts.get(j) else DIM, 12, True, 'center', True)
        self.text(517, 331, '每条序列按完后读一次灯。问号表示该情境尚未测试。', DIM, 9)
        self.box(22, 366, 1015, 185)
        self.text(40, 390, '03    最近实验', TEXT, 12, True)
        for j, label in enumerate(['序号', '设备', '课题', '角色', '情境', '预测', '实测', '结论']):
            self.text([40,115,206,359,473,587,701,811][j], 420, label, DIM, 9)
        for j, e in enumerate(a.log[-4:]):
            y = 447+j*27
            verdict = '修订情境规则' if e['revision'] else ('遇到反例' if e['surprise'] else '符合预测')
            values = [e['step'], IDS[e['device']], TOPIC[e['topic']], e['role'], e['mark'], e['predicted'], e['observed'], verdict]
            for k, v in enumerate(values):
                ink = col[e['device']] if k == 1 else (ROSE if e['surprise'] else MINT) if k == 7 else TEXT
                self.text([40,115,206,359,473,587,701,811][k], y, str(v), ink, 10, k in (1,7))
        if done:
            note = f'本组结束    未测状态预测准确率 {self.lab.evaluate():.2%}    /    新一组会保留概念库。'
        else:
            goal = dict(analogy='旧设备上的结论还成立吗？', split='同一角色在不同情境下会改变结果吗？', audit='换一个角色还能复现这个偏移吗？')
            note = f'下一项    {IDS[focus]}  /  {TOPIC[topic]}    ·    {goal[topic]}     角色 {r}，情境 {c}'
        self.text(22, 579, note, MINT, 11, True)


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
                win.swap(True)
                for _ in range(135):
                    win.lab.step()
                    win.draw()
                win.inspect()
                root.update_idletasks()
                win.swap(False)
                win.toggle()
                win.close()
                assert len(Lab(f).agent.log) == 1
                print('Desktop test passed')
            else:
                root.deiconify()
                win.toggle()
                root.mainloop()


if __name__ == '__main__':
    main()
