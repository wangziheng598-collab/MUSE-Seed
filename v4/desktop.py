"""MUSE 4.0 desktop. No network service, single instance, CPU inference."""
from pathlib import Path
import sys,os,traceback,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tkinter as tk
from tkinter import messagebox
from arena import *

BG='#0c121b'
PANEL='#131e2c'
TILE='#1b2a3b'
INK='#ebf2fc'
GREY='#a2b5cb'
MINT='#7fe6c4'
GOLD='#fec777'
LILAC='#c7a9ff'
BLUE='#74bcff'
RED='#ff91a4'
PALETTE=[MINT,GOLD,LILAC,RED]
FONT='Microsoft YaHei UI'
SAVE=ROOT4/'world.pt'
BACK=ROOT4/'previous.pt'
STAGES=['fetch','unlock','carry','result']
def label(parent,s,size=10,color=INK,bold=False):
    return tk.Label(parent,text=s,font=(FONT,size,'bold' if bold else 'normal'),bg=parent['bg'],fg=color)
def button(parent,s,fn,accent=False):
    return tk.Button(parent,text=s,command=fn,font=(FONT,10),cursor='hand2',bg=MINT if accent else '#24364c',fg=BG if accent else INK,activebackground=BLUE,activeforeground=BG,padx=15,pady=7,relief='flat',bd=0)
def text(c,x,y,s,color=INK,size=10,bold=False,anchor='w'):
    c.create_text(x,y,text=s,fill=color,font=(FONT,size,'bold' if bold else 'normal'),anchor=anchor)
def card(parent):
    return tk.Frame(parent,bg=PANEL,padx=13,pady=10)
def item(c,x,y,obj,r):
    color=PALETTE[obj//4]
    shape=obj%4
    if shape==0:c.create_oval(x-r,y-r,x+r,y+r,fill=color,outline='')
    if shape==1:c.create_rectangle(x-r,y-r,x+r,y+r,fill=color,outline='')
    if shape==2:c.create_polygon(x,y-r*1.24,x+r*1.24,y,x,y+r*1.24,x-r*1.24,y,fill=color)
    if shape==3:c.create_polygon(x,y-r*1.24,x+r*1.16,y+r*.94,x-r*1.16,y+r*.94,fill=color)
def symbols(sequence):
    return '  '.join(SIGNALS[j] for j in sequence)

class Desktop:
    def __init__(self,root,bench,test=False):
        self.root,self.b,self.test=root,bench,test
        self.running=True
        self.handle=None
        self.speed=1
        self.saved=bench.car.w.clock
        root.configure(bg=BG)
        root.title('MUSE  4.0    /    协作工坊')
        root.resizable(False,False)
        root.report_callback_exception=self.failed
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.compact=root.winfo_screenheight()<820
        box=tk.Frame(root,bg=BG,padx=16,pady=12)
        box.pack()
        top=tk.Frame(box,bg=BG)
        top.pack(fill='x',pady=(0,11))
        label(top,'MUSE    /    4.0',15,MINT,True).pack(side='left')
        label(top,'协作工坊',15,INK,True).pack(side='left',padx=18)
        self.status=label(top,'',10,MINT,True)
        self.status.pack(side='right')
        self.stats=[]
        if not self.compact:
            row=tk.Frame(box,bg=BG)
            row.pack(fill='x',pady=(0,10))
            for i,head in enumerate(['世界步数','成功交付 / 总任务','搭档协助成功','不同消息','执行器校准']):
                cell=card(row)
                cell.pack(side='left',expand=True,fill='x',padx=(0 if not i else 9,0))
                label(cell,head,9,GREY).pack(anchor='w')
                v=label(cell,'',14,INK,True)
                v.pack(anchor='w')
                self.stats.append(v)
        panels=tk.Frame(box,bg=BG)
        panels.pack(fill='x')
        scene=card(panels)
        scene.pack(side='left',fill='both')
        self.heading=label(scene,'',11,INK,True)
        self.heading.pack(anchor='w',pady=(0,8))
        self.board=tk.Canvas(scene,width=610,height=440,bg=BG,highlightthickness=0)
        self.board.pack()
        label(scene,'白圈为参照物，紫框为执行者的选择。浅蓝圆是执行者，金方是侦察员。',9,GREY).pack(anchor='w',pady=(9,0))
        side=card(panels)
        side.pack(side='left',padx=(10,0),fill='both')
        self.detail=tk.Canvas(side,width=380,height=500,bg=PANEL,highlightthickness=0)
        self.detail.pack()
        controls=tk.Frame(box,bg=BG)
        controls.pack(fill='x',pady=(12,6))
        def btn(s,f,accent=False,right=False):
            w=button(controls,s,f,accent)
            w.pack(side='right' if right else 'left',padx=(6,0) if right else (0,6))
            return w
        self.pause=btn('暂停',self.toggle,True)
        btn('单步',self.step)
        self.rate=btn('速度  1×',self.faster)
        self.noise=btn('干扰通信',self.scramble)
        self.swap=btn('更换执行器',self.replace)
        btn('保存并退出',self.close,right=True)
        btn('保存进度',self.persist,right=True)
        self.footer=label(box,'',9,GREY)
        self.footer.pack(anchor='w')
        self.refresh()
    def failed(self,t,err,tb):
        self.running=False
        self.stop_timer()
        (ROOT4/'error.log').write_text(''.join(traceback.format_exception(t,err,tb)),encoding='utf8')
        messagebox.showerror('运行已暂停',str(err))
    def stop_timer(self):
        if self.handle is not None:self.root.after_cancel(self.handle)
        self.handle=None
    def persist(self):
        if self.test:return
        tmp=ROOT4/'next.pt'
        self.b.save(tmp)
        if SAVE.exists():os.replace(SAVE,BACK)
        os.replace(tmp,SAVE)
        self.saved=self.b.car.w.clock
        self.refresh()
    def close(self):
        self.stop_timer()
        self.persist()
        self.root.destroy()
    def toggle(self):
        self.stop_timer()
        self.running=not self.running
        self.pause.config(text='暂停' if self.running else '继续')
        if self.running:self.loop()
        else:self.persist()
        self.refresh()
    def faster(self):
        self.speed={1:3,3:8,8:1}[self.speed]
        self.rate.config(text=f'速度  {self.speed}×')
    def step(self):
        if self.running:self.toggle()
        self.b.tick()
        self.refresh()
    def scramble(self):
        self.b.scramble()
        self.refresh()
    def replace(self):
        self.b.refresh_body()
        self.refresh()
    def loop(self):
        if not self.running:return
        self.handle=None
        for _ in range(self.speed):self.b.tick()
        if self.b.car.w.clock-self.saved>=240:self.persist()
        self.refresh()
        self.handle=self.root.after(103,self.loop)
    def refresh(self):
        b=self.b
        self.status.config(text=('●   运行中' if self.running else 'Ⅱ   暂停')+('     /     通信受干扰' if b.broken else ''),fg=RED if b.broken else MINT)
        for w,n in zip(self.stats,[f'{b.car.w.clock:,}',f'{b.success} / {b.episodes}',b.assisted,len(b.message_counts),b.instrument]):
            w.config(text=n)
        self.heading.config(text=f'任务 {b.episodes+(b.stage!="result"):04}     /     '+(b.feedback or ['正在取工具','正在解除机关','正在运送物体'][STAGES.index(b.stage)])+f'       ·       {b.hops} 步空间指令')
        self.noise.config(text='恢复通信' if b.broken else '干扰通信',state='disabled' if b.stage=='result' else 'normal')
        self.swap.config(state='disabled' if b.stage=='result' else 'normal')
        self.footer.config(text=f'已交付 {b.success}/{b.episodes}   ·   上次保存于 {self.saved:,} 步   ·   每 240 步存档。干扰会改变首个符号并持续到恢复，更换执行器会重新测量并取工具。')
        self.draw_board()
        self.draw_panel()
    def draw_board(self):
        c=self.board;c.delete('all')
        b=self.b
        w=b.car.w
        def pos(p):return (float(p[0])*18+24+min(0.,(float(p[0])-7)*4.5),float(p[1])*13+16)
        for i,pt in enumerate(SITES):
            x,y=pos(pt)
            edge= LILAC if b.selected==i else '#2c405a'
            c.create_rectangle(x-43,y-35,x+43,y+35,fill='#26354e' if b.selected==i else TILE,outline=edge,width=2 if b.selected==i else 1)
            lock=b.d['locks'][0,i]
            if b.opened and b.selected==i:
                text(c,x,y,'已取出',MINT,10,True,'center')
            else:
                if i==b.anchor:c.create_oval(x-22,y-29,x+22,y+15,outline=INK,dash=(3,2))
                item(c,x,y-7,b.objects[i],12)
                text(c,x,y+23,LOCKS[int(lock[:3].argmax())]+' %.2f'%float(lock[3]),GREY,9,False,'center')
        for j,p in enumerate(RACKS):
            x,y=pos(p)
            active=j==b.kind
            c.create_rectangle(x-36,y-30,x+32,y+30,fill='#24394d' if active else PANEL,outline=MINT if active else TILE)
            text(c,x-2,y-8,TOOLS[j],MINT if active else GREY,10,True,'center')
            text(c,x-2,y+12,('档位 '+str(b.grade+1)) if active else 'Ⅰ Ⅱ Ⅲ',GREY,9,False,'center')
        x,y=pos(DOCK)
        c.create_rectangle(x-25,y-36,x+24,y+35,fill=PANEL,outline=GOLD)
        text(c,x,y,'交付',GOLD,10,True,'center')
        text(c,20,19,'工具架',GREY,9)
        text(c,590,19,'边缘可环绕',GREY,9,False,'e')
        text(c,305,417,'列、行按箭头循环移动     ·     格内数字为所需出力',GREY,9,False,'center')
        if b.car.lines:
            c.create_line(*[v for p in b.car.lines[-1] for v in pos(p)],fill=BLUE,width=2,dash=(4,3))
        x,y=pos(w.square)
        c.create_rectangle(x-10,y-10,x+10,y+10,fill='#6e4727',outline=GOLD,width=3)
        x,y=pos(w.p)
        c.create_oval(x-11,y-11,x+11,y+11,fill='#16406b',outline=BLUE,width=3)
        if b.opened:item(c,x+12,y-10,b.objects[b.selected],7)
        elif b.picked:text(c,x+16,y-17,'◆',MINT,12)
        if b.stage!='result':
            x,y=pos(b.car.goal)
            c.create_oval(x-17,y-17,x+17,y+17,outline=MINT,dash=(2,3),width=2)
    def draw_panel(self):
        b=self.b
        c=self.detail;c.delete('all')
        def line(y):c.create_line(2,y,378,y,fill='#304257')
        text(c,4,15,'01    侦察员发信',GOLD,11,True)
        text(c,4,49,'私有任务',GREY)
        text(c,115,49,meaning(b.order),INK,12,True)
        text(c,4,83,'传出符号',GREY)
        text(c,115,83,symbols(b.sent),GOLD,15,True)
        text(c,4,116,'实际收到',GREY)
        text(c,115,116,symbols(b.heard),RED if b.broken else BLUE,15,True)
        line(141)
        text(c,4,165,'02    执行者判断',BLUE,11,True)
        text(c,4,196,'选择物体',GREY)
        text(c,115,196,name(b.objects[b.selected])+'    /    '+TOOLS[b.kind]+f'   {b.grade+1} 档',INK,11,True)
        text(c,4,226,'协作回信',GREY)
        text(c,115,226,'1    请求伙伴增力' if b.ask else '0    独立执行',MINT,10,True)
        text(c,4,256,'预估出力',GREY)
        text(c,115,256,f"{b.expect:.2f}    /    需要 {float(b.d['locks'][0,b.selected,3]):.2f}",INK,10,True)
        line(280)
        text(c,4,303,'03    自身能力估计',MINT,11,True)
        text(c,372,303,'白线为实际能力',GREY,9,False,'e')
        for i,tool in enumerate(TOOLS):
            y=336+i*30
            text(c,4,y,tool,GREY)
            c.create_rectangle(80,y-4,303,y+4,fill='#293a51',outline='')
            c.create_rectangle(80,y-4,80+float(b.estimate[i])*165,y+4,fill=BLUE if i!=b.kind else MINT,outline='')
            x=80+float(b.capacity[0,i])*165
            c.create_line(x,y-7,x,y+7,fill=INK,width=2)
            text(c,370,y,'%.2f'%float(b.estimate[i]),INK,10,True,'e')
        line(421)
        text(c,4,444,'最近交付',GREY)
        for j,r in enumerate(b.journal[-16:]):
            x=92+j*17
            c.create_rectangle(x,439,x+11,450,fill=MINT if r['success'] else RED,outline='')
        text(c,4,478,('上次结果    '+b.journal[-1]['reason']) if b.journal else '等待第一次交付',INK,10)
def main():
    root=tk.Tk()
    root.withdraw()
    test='--test' in sys.argv
    path=ROOT4/'seed.pt'
    if not test:
        lock=(ROOT4/'session.lock').open('a+b')
        lock.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            messagebox.showinfo('MUSE','4.0 已在运行，请切换到协作工坊窗口。')
            return
        path=next((p for p in (SAVE,ROOT4/'next.pt',BACK) if p.exists()),path)
    d=Desktop(root,Bench(source=path),test)
    if test:
        d.loop();d.step();d.replace();d.scramble();d.scramble();d.faster()
        for _ in range(85):d.step()
        root.update_idletasks()
        print('GUI OK',root.winfo_reqwidth(),root.winfo_reqheight(),d.b.episodes)
        d.close()
    else:
        root.deiconify()
        d.loop()
        root.mainloop()
if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT4/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        if '--test' in sys.argv:raise
        messagebox.showerror('MUSE',str(exc))

