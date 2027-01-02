"""Adaptive diagnosis workbench, local Tk client."""
import os,sys,traceback,tempfile
from contextlib import nullcontext
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from workshop import Session, ROOT, label, KEYS, measure, PAIRS
from arena import SITES, RACKS, DOCK, TOOLS
import tkinter as tk
from tkinter import messagebox
BG='#0b131e'
CARD='#142233'
GRID='#27394c'
INK='#edf5ff'
MUTE='#a5bbd3'
GREEN='#81e6c1'
AMBER='#ffc67d'
PINK='#ff9b9d'
BLUE='#73bbff'
FONT='Microsoft YaHei UI'

class Window:
    def __init__(self,root,session):
        self.root=root
        self.s=session
        self.running=True
        self.job=None
        self.speed=1
        self.age=0
        root.title('MUSE  5.0    /    主动诊断实验台')
        root.resizable(False,False)
        root.config(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.report_callback_exception=self.fail
        self.c=tk.Canvas(root,width=1040,height=610,bg=BG,highlightthickness=0)
        self.c.pack()
        row=tk.Frame(root,bg=BG,padx=18,pady=12)
        row.pack(fill='x')
        def button(text,command,primary=False,right=False):
            b=tk.Button(row,text=text,command=command,relief='flat',bd=0,fg=BG if primary else INK,
                bg=GREEN if primary else GRID,activebackground=BLUE,activeforeground=BG,cursor='hand2',
                padx=16,pady=8,font=(FONT,10))
            b.pack(side='right' if right else 'left',padx=4)
            return b
        self.play=button('暂停',self.toggle,True)
        button('单步',self.once)
        self.rate=button('速度  1×',self.faster)
        self.sensor=button('读数噪声  0%',self.switch)
        button('保存并退出',self.close,right=True)
        button('查看原理',self.help,right=True)
        self.draw()
    def help(self):
        self.stop()
        messagebox.showinfo('实验说明','虚拟执行器有 A 到 E 五种脉冲。若连续发出某个禁用的有序脉冲对，出力便下降。例如 AB 可能有问题，BA 却没有。每次重置后只看一次最终读数。\n\n模型选择最能区分剩余假设的六脉冲实验。达到 99% 模型置信度后，重排五个启动脉冲，再让 v4 搭档取工具并尝试交付。\n\n可在诊断阶段切换噪声，当前测试记录会重置。没有足够证据就跳过交付。此模拟器不能诊断真实设备。')
    def switch(self):
        self.s.change_noise()
        self.draw()
    def faster(self):
        self.speed={1:3,3:6,6:1}[self.speed]
        self.rate.config(text=f'速度  {self.speed}×')
    def cancel(self):
        if self.job is not None:self.root.after_cancel(self.job)
        self.job=None
    def fail(self,t,e,tb):
        self.cancel()
        (ROOT/'error.log').write_text(''.join(traceback.format_exception(t,e,tb)),encoding='utf8')
        messagebox.showerror('已暂停',str(e))
    def stop(self):
        self.running=False
        self.cancel()
        self.play.config(text='继续')
        self.s.save()
        self.draw()
    def toggle(self):
        if self.running:self.stop()
        else:
            self.running=True
            self.play.config(text='暂停')
            self.loop()
    def close(self):
        self.stop()
        self.root.destroy()
    def once(self):
        self.stop()
        self.s.step()
        self.draw()
    def loop(self):
        self.job=None
        if not self.running:return
        self.s.step()
        self.age+=1
        if self.age%64==0 or self.s.phase in ['result','uncertain']:self.s.save()
        self.draw()
        delay=dict(probe=750,execute=103,result=2400,uncertain=2400)[self.s.phase]
        self.job=self.root.after(max(16,delay//self.speed),self.loop)
    def box(self,x,y,w,h,fill=CARD):
        self.c.create_rectangle(x,y,x+w,y+h,fill=fill,outline='')
    def text(self,x,y,t,color=INK,size=10,bold=False,anchor='w',mono=False):
        self.c.create_text(x,y,text=t,fill=color,anchor=anchor,font=('Consolas' if mono else FONT,size,'bold' if bold else 'normal'))
    def chain(self,x,y,word,active=True):
        colors=[BLUE,AMBER,GREEN,'#c3afff',PINK]
        for i,ch in enumerate(word):
            self.box(x+i*32,y-12,26,25,GRID)
            self.text(x+i*32+13,y,ch,colors[KEYS.index(ch)] if active else MUTE,12,True,'center',True)
    def draw(self):
        self.c.delete('all')
        s=self.s
        b=s.bench
        d=s.diag
        ready=s.phase in ['execute','result']
        done=s.phase=='result'
        stage={'probe':'主动探测','execute':'验证方案','result':'交付结果','uncertain':'证据不足'}[s.phase]
        self.sensor.config(text=f'读数噪声  {s.noise:.0%}',state='normal' if s.phase=='probe' else 'disabled')
        self.text(22,31,'MUSE   /   5.0',GREEN,17,True,mono=True)
        self.text(236,30,'主动诊断实验台',INK,15,True)
        self.text(1016,30,('●  运行中' if self.running else 'Ⅱ  暂停')+'     /     本轮 '+stage,GREEN,11,True,'e')
        for i,(head,value) in enumerate([('虚拟设备',f'#{s.round:04}'),('读取次数',f'{len(d.history)} / {s.budget}'),('诊断正确',str(s.solved)),('交付成功',str(s.completed)),('世界步数',f'{b.car.w.clock:,}')]):
            x=22+i*201
            self.box(x,63,192,69)
            self.text(x+14,81,head,MUTE,9)
            self.text(x+14,108,value,INK,16,True,mono=True)
        for x,w,title in [(22,354,'01    测试记录'),(386,309,'02    隐藏故障推断'),(705,313,'03    协作工坊')]:
            self.box(x,145,w,413)
            self.text(x+15,170,title,INK,12,True)
        self.text(40,201,'轮次',MUTE)
        self.text(91,201,'脉冲顺序',MUTE)
        self.text(319,201,'读数',MUTE,anchor='center')
        if not d.history:self.text(40,254,'正在选择第一组测试脉冲…',MUTE)
        for j,(q,r,_,__) in enumerate(d.history[-9:]):
            y=231+j*36
            self.text(45,y,f'{max(0,len(d.history)-9)+j+1:02}',MUTE,11,mono=True)
            self.chain(86,y,s.design.programs[q])
            self.text(319,y,'掉力' if r else '正常',PINK if r else GREEN,10,True,'center')
        self.text(402,205,'当前概率最高的候选',MUTE)
        vals,ids=d.p.topk(5)
        for j,(k,v) in enumerate(zip(ids.tolist(),vals.tolist())):
            y=235+j*31
            self.text(403,y,label(s.design.hypotheses[k]),INK if v else MUTE)
            self.box(492,y-4,108,8,GRID)
            self.box(492,y-4,int(v*108),8,GREEN if j==0 else BLUE)
            self.text(677,y,f'{v:.1%}',MUTE,10,False,'e')
        self.text(404,400,'原启动顺序',MUTE)
        self.chain(515,400,KEYS,False)
        self.text(404,443,'建议顺序',GREEN)
        if ready:self.chain(515,443,b.cycle)
        elif s.phase=='uncertain':self.text(515,443,'本轮不放行',PINK)
        else:self.text(515,443,'等待证据',MUTE)
        self.text(403,491,'推断    '+(label(d.result()) if ready else '暂不下结论'),BLUE,11,True)
        self.text(403,526,'真值    '+(label(b.hidden) if done or s.phase=='uncertain' else '验证结束后揭晓'),AMBER)
        self.box(719,195,284,249,BG)
        def xy(p):return 719+float(p[0])*9,195+float(p[1])*8
        for j,p in enumerate(SITES):
            x,y=xy(p)
            self.box(x-17,y-17,34,34,GRID if j!=b.selected else '#463e65')
            self.text(x,y,f'{j+1:02}',INK if j==b.selected else MUTE,10,True,'center')
        for j,p in enumerate(RACKS):
            x,y=xy(p)
            self.text(x,y,TOOLS[j],GREEN if b.kind==j else MUTE,8,True,'center')
        x,y=xy(DOCK)
        self.text(x,y-24,'交付',AMBER,9,True,'center')
        x,y=xy(b.car.w.square)
        self.c.create_rectangle(x-6,y-6,x+6,y+6,outline=AMBER,width=2)
        x,y=xy(b.car.w.p)
        self.c.create_oval(x-8,y-8,x+8,y+8,outline=BLUE,width=3)
        self.text(722,470,f'目标 {b.selected+1:02}    /    {TOOLS[b.kind]} {b.grade+1} 档    /    '+('协作' if b.ask else '独立'),MUTE)
        current={'fetch':'领取工具','unlock':'解除机关','carry':'运送物体','result':b.feedback}[b.stage]
        self.text(722,500,current if ready else '等待诊断',GREEN if not done or b.won else PINK,12,True)
        if done:self.text(722,533,'原顺序'+('掉力' if measure(KEYS,b.hidden) else '正常')+'    /    新顺序'+('掉力' if measure(b.cycle,b.hidden) else '正常'),AMBER)
        self.text(22,587,'每次只读一次最终状态。AB 与 BA 可能触发不同故障。仅限模拟实验，暂停或退出时自动保存。',MUTE)
def main():
    root=tk.Tk()
    root.withdraw()
    test='--test' in sys.argv
    with tempfile.TemporaryDirectory() if test else nullcontext(ROOT) as directory:
        folder=Path(directory)
        with (folder/'session.lock').open('a+b') as lock:
            run(root,lock,folder,test)

def run(root,lock,folder,test):
    try:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        if test:raise
        messagebox.showinfo('MUSE','已有一个 v5.0 窗口。')
        return
    s=Session(folder/'world.pt')
    win=Window(root,s)
    if test:
        win.switch();win.once();win.switch();win.faster()
        for _ in range(100):
            s.step()
            win.draw()
        root.update_idletasks()
        win.close()
        assert Session(folder/'world.pt').round==s.round>1
        print('GUI OK',s.round,s.completed)
    else:
        root.deiconify()
        win.loop()
        root.mainloop()
if __name__=='__main__':main()
