"""Widgets for the single-window A4 bench. All image pages use the same canvas."""
import tkinter as tk
from tkinter import ttk
from netcam import DEFAULT_URL
from vision import GLARE_MODE, MODES

INK='#182f3e'
NAV='#102735'
MUTED='#526c7b'
TEAL='#006f65'
MINT='#5fe3c3'
PAPER='#ffffff'
BG='#eef3f5'
FONT='Microsoft YaHei UI'
PAGES=('图形识别','相机标定','A4 平面标定','平面精度检查','云台测试','闭环联调','仿真与记录')
GLYPHS=('\ue722','\ue7c9','\ue739','\ue9d9','\ue7c1','\ue9d5','\ue9d2')
TEST_STEP=20            # 双轴小角度测试每次偏转的角度，单位：度（改这里即可调整幅度）
NET_HINT='手机 IP 摄像头、MJPEG 视频流或 JPEG 快照 · 点此按钮打开或关闭'


def work_area(root):
    """Usable desktop rectangle, excluding the Windows taskbar."""
    try:
        import ctypes
        from ctypes import wintypes
        rect=wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030,0,ctypes.byref(rect),0) and rect.right>rect.left:
            return rect.left,rect.top,rect.right,rect.bottom
    except Exception:
        pass
    return 0,0,root.winfo_screenwidth(),root.winfo_screenheight()


def text(parent,label,size=10,color=INK,bold=False,**kw):
    args={'textvariable':label} if isinstance(label,tk.Variable) else {'text':label}
    return tk.Label(parent,font=(FONT,size,'bold' if bold else 'normal'),fg=color,bg=parent['bg'],
                    anchor='w',justify='left',**args,**kw)


class Layout:
    def build(self):
        r=self.root
        r.title('Sulphur的云台视觉工作台')
        area=work_area(r)
        screen_w,screen_h=r.winfo_screenwidth(),r.winfo_screenheight()
        left,top,right,bottom=area if (area[2]-area[0]>400 and area[3]-area[1]>400) else (0,0,screen_w,screen_h)
        avail_w,avail_h=right-left,bottom-top
        width=min(1410,max(1020,avail_w-48))
        height=min(870,max(600,avail_h-24))
        x=left+max(0,(avail_w-width)//2)
        y=top+max(0,(avail_h-height)//3)
        r.geometry(f'{width}x{height}+{x}+{y}')
        r.minsize(min(1020,width),min(600,height))
        r.configure(bg=BG)
        r.option_add('*Font',(FONT,10))
        style=ttk.Style(r)
        style.theme_use('clam')
        style.configure('.',font=(FONT,10),foreground=INK,background=PAPER)
        style.configure('TCombobox',padding=5,arrowsize=13,bordercolor='#c8d5da',arrowcolor=INK)
        style.map('TCombobox',fieldbackground=[('readonly',PAPER)],selectbackground=[('readonly',PAPER)],
                  selectforeground=[('readonly',INK)])
        style.configure('TEntry',padding=3,bordercolor='#c8d5da')
        style.configure('TButton',font=(FONT,10),background='#edf3f6',borderwidth=0,padding=(6,7),relief='flat')
        style.map('TButton',background=[('active','#d8e7ed'),('pressed','#c5dbe1')])
        for name,col,hover in [('Go',TEAL,'#005a53'),('Stop','#ac3539','#8f3033')]:
            style.configure(name+'.TButton',foreground='white',background=col,font=(FONT,10,'bold'))
            style.map(name+'.TButton',background=[('active',hover),('pressed',hover)])
        style.configure('TNotebook',background=PAPER,borderwidth=0)
        style.configure('TNotebook.Tab',padding=(8,6),borderwidth=0,background='#edf3f6')
        style.map('TNotebook.Tab',background=[('selected','#d7f4ed')],foreground=[('selected',TEAL)])
        style.configure('Horizontal.TProgressbar',background=TEAL,troughcolor=BG,borderwidth=0)
        style.configure('Treeview',rowheight=26,background=PAPER,fieldbackground=PAPER,borderwidth=0)
        style.configure('Treeview.Heading',font=(FONT,9,'bold'),foreground=MUTED,background=BG,relief='flat')
        style.map('Treeview',background=[('selected','#cef1e6')],foreground=[('selected',TEAL)])
        bar=tk.Frame(r,bg=NAV,width=169)
        bar.pack(side='left',fill='y')
        bar.pack_propagate(False)
        brand=tk.Frame(bar,bg=NAV)
        brand.pack(fill='x',padx=16,pady=(22,19))
        icon=tk.Canvas(brand,width=37,height=40,bg=NAV,highlightthickness=0)
        icon.pack(side='left',padx=(0,8))
        for x,y,dx,dy in [(4,5,1,1),(33,5,-1,1),(4,34,1,-1),(33,34,-1,-1)]:
            icon.create_line(x+dx*8,y,x,y,x,y+dy*8,width=3,fill=MINT)
        icon.create_oval(12,13,25,26,width=3,outline='white')
        text(brand,'云台视觉',14,'white',True).pack(anchor='w')
        text(brand,'A4  VISION',8,MINT,True).pack(anchor='w')
        self.navigation=[]
        for idx,title in enumerate(PAGES):
            if idx in (0,4,6):
                text(bar,{0:'视觉测量',4:'设备控制',6:'数据'}[idx],9,'#86a4b3').pack(anchor='w',padx=20,pady=(14,6))
            b=tk.Frame(bar,bg=NAV,cursor='hand2')
            b.pack(fill='x',padx=9,pady=2)
            strip=tk.Frame(b,width=3,bg=NAV)
            strip.pack(side='left',fill='y')
            pic=tk.Label(b,text=GLYPHS[idx],font=('Segoe MDL2 Assets',12),bg=NAV)
            pic.pack(side='left',padx=(9,6))
            label=text(b,title,10)
            label.pack(side='left',pady=10)
            for w in (b,strip,pic,label):
                w.bind('<Button-1>',lambda e,i=idx:self.guard(lambda:self.go(i)))
            self.navigation.append((b,strip,pic,label))
        self.folder_label=tk.StringVar()
        text(bar,self.folder_label,9,'#b1c9d1',wraplength=145).pack(side='bottom',anchor='w',padx=16,pady=17)
        head=tk.Frame(r,bg=PAPER,padx=17,pady=12)
        head.pack(fill='x')
        row=tk.Frame(head,bg=PAPER)
        row.pack(fill='x')
        self.title_var=tk.StringVar()
        text(row,self.title_var,15,INK,True).pack(side='left')
        def top(caption,action,primary=False):
            b=self.btn(row,caption,action)
            if primary:b.configure(style='Go.TButton')
            b.pack(side='right',padx=(6,0))
            return b
        self.cam_button=top('打开相机',self.camera,True)
        top('刷新',self.refresh)
        self.cameras=ttk.Combobox(row,state='readonly',width=19)
        self.cameras.pack(side='right',padx=(8,0))
        top('载入图片',self.import_image)
        top('参考照片',self.restore_ref)
        self.exposure_button=top('曝光',self.toggle_exposure)
        self.exposure_button.configure(width=11)
        net=tk.Frame(head,bg=PAPER)
        net.pack(fill='x',pady=(8,0))
        text(net,'网络相机',9,MUTED).pack(side='left')
        self.net_url=tk.StringVar(value=DEFAULT_URL)
        self.net_entry=ttk.Entry(net,textvariable=self.net_url,width=24)
        self.net_entry.pack(side='left',padx=(6,8))
        self.net_entry.bind('<Return>',lambda e:self.guard(self.network_camera))
        self.net_button=self.btn(net,'打开网络相机',self.network_camera)
        self.net_button.pack(side='left')
        self.net_hint=tk.StringVar(value=NET_HINT)
        self.net_default=NET_HINT
        self.net_notice=text(net,self.net_hint,9,MUTED)
        self.net_notice.pack(side='right')
        foot=tk.Frame(r,bg='#dfecef',padx=14,pady=6)
        foot.pack(side='bottom',fill='x')
        self.btn(foot,'停止  Esc',self.stop).pack(side='right',padx=(10,0))
        list(foot.winfo_children())[-1].configure(style='Stop.TButton',width=11)
        self.note=tk.StringVar()
        self.notice=text(foot,self.note,10,INK,wraplength=800)
        self.notice.pack(side='left',fill='x',expand=True)
        foot.bind('<Configure>',lambda e:self.notice.configure(wraplength=max(400,e.width-155)))
        body=tk.Frame(r,bg=BG)
        body.pack(fill='both',expand=True,padx=14,pady=14)
        dock=tk.Frame(body,bg=PAPER,width=364)
        dock.pack(side='right',fill='y',padx=(13,0))
        dock.pack_propagate(False)
        self.scroller=tk.Canvas(dock,bg=PAPER,highlightthickness=0)
        self.scrollbar=ttk.Scrollbar(dock,orient='vertical',command=self.scroller.yview)
        self.scroller.configure(yscrollcommand=self.scrollbar.set)
        self.scroller.pack(side='left',expand=True,fill='both')
        self.panel=tk.Frame(self.scroller,bg=PAPER)
        self.panelid=self.scroller.create_window(0,0,window=self.panel,anchor='nw')
        self.panel.bind('<Configure>',self.resize_panel)
        self.scroller.bind('<Configure>',self.resize_panel)
        r.bind_all('<MouseWheel>',self.wheel,add=True)
        main=tk.Frame(body,bg=PAPER,padx=11,pady=9)
        main.pack(fill='both',expand=True)
        upper=tk.Frame(main,bg=PAPER)
        upper.pack(fill='x',pady=(0,8))
        self.source_text=tk.StringVar()
        self.device=tk.StringVar()
        text(upper,self.source_text,10,TEAL,True).pack(side='left')
        text(upper,self.device,9,MUTED).pack(side='right')
        self.exposure_panel=panel=tk.Frame(main,bg=PAPER)
        def exposure_action(parent,caption,action,**layout):
            button=self.btn(parent,caption,action)
            button.configure(width=0)
            button.pack(side='left',**layout)
        row=tk.Frame(panel,bg=PAPER)
        row.pack(fill='x',pady=(0,3))
        text(row,'照片亮度',9,TEAL,True).pack(side='left')
        self.ev_slider=ttk.Scale(row,from_=-2,to=1,orient='horizontal',length=85)
        self.ev_slider.pack(side='left',fill='x',expand=True,padx=8)
        self.ev_slider.set(-.7)
        self.ev_slider.configure(command=self.set_ev)
        exposure_action(row,'复原',lambda:self.set_ev(0),padx=(0,4))
        exposure_action(row,'另存调光照片',self.save_exposed)
        row=tk.Frame(panel,bg=PAPER)
        row.pack(fill='x',pady=(0,4))
        exposure_action(row,'相机降一档',self.lower_camera_exposure)
        exposure_action(row,'恢复自动',self.auto_camera_exposure,padx=4)
        self.camera_ev=tk.StringVar(value='相机未打开')
        text(row,self.camera_ev,9,MUTED,wraplength=210).pack(side='left',fill='x',expand=True)
        self.set_ev(-.7)
        self.canvas=tk.Canvas(main,bg='#111f27',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Button-1>',self.click)
        self.canvas.bind('<Configure>',lambda e:self.paint())
        self.readout=tk.StringVar()
        text(main,self.readout,9,MUTED,wraplength=600).pack(fill='x',pady=(8,0))
        self.panels=[tk.Frame(self.panel,bg=PAPER,padx=14 if i!=5 else 4,pady=13 if i!=5 else 5) for i in range(len(PAGES))]
        self.tools()
        self.tabs=ttk.Notebook(self.panels[5])
        self.tabs.pack(fill='both',expand=True)
        self.pages=[ttk.Frame(self.tabs,padding=8) for _ in range(3)]
        for p,name in zip(self.pages,['1  安装','2  自动标定','3  定位']):
            self.tabs.add(p,text=name)
        self.setup_pages()
        self.tabs.bind('<<NotebookTabChanged>>',self.page_changed)
        r.bind('<Escape>',self.stop)
        r.bind('<KeyPress>',self.shortcut,add='+')
        r.bind('<KeyRelease>',self.release_number,add='+')
        r.protocol('WM_DELETE_WINDOW',self.close)

    def resize_panel(self,event):
        c=self.scroller
        width,height=c.winfo_width(),c.winfo_height()
        if width<3 or height<3:return
        c.itemconfigure(self.panelid,width=width)
        c.configure(scrollregion=c.bbox('all'))
        if self.panel.winfo_reqheight()>height:
            if not self.scrollbar.winfo_manager():self.scrollbar.pack(side='right',fill='y',before=c)
        else:
            self.scrollbar.pack_forget()
            c.yview_moveto(0)

    def wheel(self,event):
        if str(event.widget).startswith(str(self.panel)) and self.scrollbar.winfo_manager():
            if not isinstance(event.widget,(ttk.Combobox,ttk.Treeview)):
                self.scroller.yview_scroll(-1 if event.delta>0 else 1,'units')

    def tools(self):
        def line(p,t):text(p,t,10,MUTED,wraplength=307).pack(fill='x',pady=(3,9))
        def title(p,t):text(p,t,12,INK,True).pack(fill='x',pady=(2,6))
        def action(p,t,f,primary=False):
            b=self.btn(p,t,f)
            if primary:b.configure(style='Go.TButton')
            b.pack(fill='x',pady=3)
            return b
        p=self.panels[0]
        title(p,'实验准备')
        action(p,'新建本次实验',self.new_experiment,True)
        self.experiment_text=tk.StringVar()
        line(p,self.experiment_text)
        action(p,'四种图形按键定位   1–4',self.open_shape_keys)
        self.stats=tk.StringVar()
        text(p,self.stats,11,TEAL,True).pack(fill='x',pady=(0,6))
        self.listing=ttk.Treeview(p,columns=('id','name','x','y'),show='headings',height=10,selectmode='browse')
        for k,l,w in [('id','编号',43),('name','形状',74),('x','X / mm',73),('y','Y / mm',73)]:
            self.listing.heading(k,text=l)
            self.listing.column(k,width=w,minwidth=30,anchor='center')
        self.listing.pack(fill='x',pady=(0,8))
        self.listing.bind('<<TreeviewSelect>>',self.choose_row)
        self.methods=[]
        self.method=tk.StringVar(value='自动区分底纸')
        self.method_choice(p)
        self.mask_button=action(p,'查看色块',self.toggle_mask)
        action(p,'保存识别结果',self.save_result,True)
        action(p,'查看定位参数',lambda:self.go(5))
        line(p,'点击图形或表格行可选中纸片。固定编号按参考照片匹配，未匹配的图形以临时编号显示。')
        p=self.panels[1]
        title(p,'镜头内参')
        self.intr_text=tk.StringVar()
        line(p,self.intr_text)
        action(p,'打开打印版棋盘格',self.print_board)
        line(p,'A4 横向按 100% 打印，20 mm 方格。固定相机，移动棋盘至画面各处并改变倾角。')
        self.chess_label=tk.StringVar(value='新采集   0 / 12')
        text(p,self.chess_label,11,TEAL,True).pack(fill='x',pady=(10,3))
        self.bar=ttk.Progressbar(p,maximum=12)
        self.bar.pack(fill='x',pady=(3,12))
        action(p,'采集一张   C',self.snap,True)
        action(p,'计算并保存内参',self.solve)
        action(p,'新一组采集',self.reset_capture)
        action(p,'下一步 · 新建本次实验',self.new_experiment)
        line(p,'也可以载入已拍摄的图片逐张采集。照片逐张保存在本机。')
        p=self.panels[2]
        title(p,'A4 四角定位')
        line(p,self.experiment_text)
        action(p,'新建本次实验 · 清空旧标定选择',self.new_experiment)
        self.plane_hint=tk.StringVar()
        line(p,self.plane_hint)
        self.point_text=tk.StringVar()
        text(p,self.point_text,11,TEAL,True).pack(fill='x',pady=6)
        line(p,'让长边保持水平，按左上 → 右上 → 右下 → 左下的顺序点选四角。第四点选好后预览校正画面。')
        action(p,'顺时针旋转 90°',self.rotate)
        action(p,'撤销上一个点',self.undo_corner)
        action(p,'重选四角',self.clear_plane)
        self.method_choice(p)
        action(p,'保存并应用平面标定',self.commit_plane,True)
        action(p,'仅预览识别，不保存标定',self.quick_view)
        self.mode_hint=tk.StringVar()
        line(p,self.mode_hint)
        clear=action(p,'清空手动确认 · 保留四角',self.clear_confirmations)
        def explain_mode(*_):
            clear.pack_forget()
            if self.method.get()==GLARE_MODE:
                self.mode_hint.set('蓝框表示自动补识别的发白纸片，无需点选。若反光遮住轮廓，请调整光照。')
            elif self.method.get()=='仅彩色纸片':
                self.mode_hint.set('橙色问号不计入总数。点问号加入，再点绿框撤销。')
                clear.pack(fill='x',pady=3)
            else:
                self.mode_hint.set('彩纸反光时可选「彩纸 · 自动抗反光」。')
        self.method.trace_add('write',explain_mode)
        explain_mode()
        p=self.panels[3]
        title(p,'54 点精度检查')
        line(p,'将按原尺寸打印的平整棋盘格与 A4 底纸四边对齐。相机、焦距和底纸位置保持不变。')
        action(p,'检查并保存   C',self.verify,True)
        self.validation=tk.StringVar(value='尚未检查')
        text(p,self.validation,11,TEAL,True,wraplength=305).pack(fill='x',pady=12)
        line(p,'使用原有平面变换计算毫米偏差，不会修改标定。结果包含打印和对齐误差。')
        action(p,'打开检查记录',lambda:self.open_dir('平面精度检查'))
        p=self.panels[4]
        title(p,'双轴小角度测试')
        line(p,f'先关闭光源，检查线缆和支架行程。单次偏转 {TEST_STEP}°，选中动作后需确认才会连接开发板。')
        self.test_port=ttk.Combobox(p,state='readonly')
        self.test_port.pack(fill='x',pady=(0,10))
        action(p,'双轴回中   90°',lambda:self.test_move('center'))
        action(p,f'底部轴   90° → {90+TEST_STEP}° → 90°',lambda:self.test_move('yaw'))
        action(p,f'俯仰轴   90° → {90-TEST_STEP}° → 90°',lambda:self.test_move('pitch'))
        action(p,'底部中位重复性测试',lambda:self.test_move('repeat'))
        self.motor_msg=tk.StringVar(value='串口未打开')
        text(p,self.motor_msg,10,TEAL,True,wraplength=310).pack(fill='x',pady=12)
        line(p,'回执仅代表指令已接收。请观察实际运动。按 Esc 停止，断电后才能调整接线。')
        p=self.panels[6]
        title(p,'离线仿真')
        line(p,'用当前标定照片中的图形重算开环和闭环偏差，无需摄像头或串口。')
        action(p,'运行对比仿真',self.run_demo,True)
        self.compare_button=action(p,'查看参考照片',self.toggle_chart)
        action(p,'在浏览器打开完整报告',self.open_report)
        self.report_info=tk.StringVar()
        line(p,self.report_info)
        title(p,'历史数据')
        self.records=ttk.Combobox(p,state='readonly')
        self.records.pack(fill='x',pady=4)
        action(p,'载入历史平面 · 仅预览与仿真',self.switch_record)
        for t,sub in [('识别图片','取景记录'),('相机标定','标定记录'),('平面标定','平面标定记录'),('现场与仿真','阶段三记录')]:
            action(p,'打开'+t,lambda name=sub:self.open_dir(name))

    def method_choice(self,p):
        box=ttk.Combobox(p,values=list(MODES),textvariable=self.method,state='readonly')
        box.pack(fill='x',pady=(5,7))
        box.bind('<<ComboboxSelected>>',lambda e:self.guard(self.redraw))
        self.methods.append(box)

    def draw_comparison(self,w,h):
        c=self.canvas
        modes=list(self.comparison)
        colors=['#96b8df','#f5bd65',MINT]
        n=len(self.ref)
        if not n:return
        def label(x,y,value,color='white',size=10,bold=False,anchor='w'):
            c.create_text(x,y,text=value,anchor=anchor,fill=color,
                          font=(FONT,size,'bold' if bold else 'normal'))
        label(22,27,'各纸片中心偏差',size=13,bold=True)
        label(w-20,27,'离线仿真   /   mm','#b8ceda',anchor='e')
        for j,mode in enumerate(modes):
            left=23+j*(w-34)/3
            c.create_rectangle(left,55,left+10,65,fill=colors[j],outline='')
            label(left+16,60,mode,colors[j],9)
        x0,x1=101,w-55
        top,bottom=89,h-40
        maxerr=max(2,max(max(series) for series in self.comparison.values()))
        step=(x1-x0)/maxerr
        stride=(bottom-top)/n
        if stride<13:
            label(22,100,'图形数量过多，请打开完整报告查看明细。')
            return
        for i,item in enumerate(self.ref):
            center=top+(i+.5)*stride
            label(18,center,f'{i+1:02d}  '+self.shape_names[item.kind],'#c8dbe1',9)
            for j,mode in enumerate(modes):
                val=self.comparison[mode][i]
                y=center+(j-1)*stride*.218
                end=x0+step*val
                c.create_line(x0,y,max(end,x0+1),y,fill=colors[j],width=max(2,min(7,stride*.16)))
                if j==2:label(end+7,y,f'{val:.2f}',MINT,9,True)
        c.create_line(x0+step*2,top-5,x0+step*2,bottom,fill='#f0f4f7',dash=(4,4))
        label(x0+step*2,bottom+17,'2 mm 阈值',size=9,anchor='center')
        label(x0-8,bottom+17,'0',size=9,anchor='e')
