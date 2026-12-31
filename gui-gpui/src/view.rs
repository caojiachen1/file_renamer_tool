use super::*;

const BG: u32 = 0x202020;
const PANEL: u32 = 0x242424;
const RAISED: u32 = 0x2d2d2e;
const HOVER: u32 = 0x3a3a3c;
const LINE: u32 = 0x363638;
const SOFT: u32 = 0x2c2c2e;
const FG: u32 = 0xe8e8ea;
const MUTED: u32 = 0xa0a0a4;
const FAINT: u32 = 0x808084;
const WHITE: u32 = 0xffffff;
const RANK: [u32; 6] = [0xe27411, 0xcbcf05, 0x20aa2d, 0x9f3af1, 0xc53770, 0x15a3ff];

fn row() -> Div {
    div().flex().items_center()
}
fn col() -> Div {
    div().flex().flex_col()
}
fn panel() -> Div {
    col()
        .rounded(px(10.))
        .bg(rgb(PANEL))
        .border_1()
        .border_color(rgb(LINE))
        .overflow_hidden()
}
fn label(t: impl Into<SharedString>, size: f32, color: u32) -> Div {
    div()
        .text_size(px(size))
        .text_color(rgb(color))
        .whitespace_nowrap()
        .child(t.into())
}
fn glyph(c: &'static str, size: f32, color: u32) -> Div {
    label(c, size, color)
        .font_family("Segoe MDL2 Assets")
        .line_height(px(size))
}
fn strong(t: impl Into<SharedString>, size: f32) -> Div {
    label(t, size, WHITE).font_weight(FontWeight::SEMIBOLD)
}
fn spacer() -> Div {
    div().flex_1().min_w_0()
}
fn divider() -> Div {
    div()
        .flex_none()
        .w(px(1.))
        .h(px(18.))
        .bg(rgb(LINE))
        .mx(px(6.))
}
fn count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',')
        }
        out.push(c)
    }
    out
}
fn volume(bytes: u64) -> String {
    let mut n = bytes as f64;
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"] {
        if n < 1024. {
            return if unit == "B" {
                format!("{bytes} B")
            } else {
                format!("{n:.1} {unit}")
            };
        }
        n /= 1024.;
    }
    format!("{n:.1} PiB")
}
fn btn(
    cx: &Context<Renamer>,
    id: &'static str,
    title: impl Into<SharedString>,
    a: Command,
    active: bool,
    enabled: bool,
) -> Stateful<Div> {
    row()
        .id(id)
        .flex_none()
        .justify_center()
        .h(px(30.))
        .px(px(11.))
        .gap(px(7.))
        .rounded(px(6.))
        .border_1()
        .border_color(rgb(if active { WHITE } else { LINE }))
        .bg(rgb(if active { WHITE } else { PANEL }))
        .text_color(rgb(if active { 0x121212 } else { FG }))
        .text_size(px(13.))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .when(!enabled, |d| d.opacity(0.42))
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| s.bg(rgb(if active { 0xe0e0e0 } else { HOVER })))
                .on_click(cx.listener(move |app, _, _, cx| app.act(a, cx)))
        })
        .child(title.into())
}
fn status(s: Status) -> &'static str {
    match s {
        Status::Ready => "待重命名",
        Status::Conflict => "同名冲突",
        Status::ReadError => "读取失败",
        Status::WriteError => "写入失败",
        Status::Changed => "文件已变更",
        Status::Same => "无需更改",
        Status::Renamed => "已重命名",
    }
}

// Small version of the ranked blocks used in the type panel.
fn mark() -> Div {
    let tile = |color| div().flex_1().size_full().bg(rgb(color));
    row()
        .w(px(70.))
        .h(px(55.))
        .gap(px(3.))
        .rounded(px(7.))
        .overflow_hidden()
        .child(
            col()
                .w(px(38.))
                .h_full()
                .gap(px(3.))
                .child(div().h(px(34.)).bg(rgb(RANK[0])))
                .child(
                    row()
                        .flex_1()
                        .gap(px(3.))
                        .child(tile(RANK[2]))
                        .child(tile(RANK[4])),
                ),
        )
        .child(
            col()
                .flex_1()
                .h_full()
                .gap(px(3.))
                .child(tile(RANK[1]))
                .child(div().h(px(15.)).bg(rgb(RANK[3])))
                .child(div().h(px(10.)).bg(rgb(RANK[5]))),
        )
}

// Geometry shared by paint and hit testing, in logical window coordinates.
struct Thumb {
    origin: Pixels,
    top: Pixels,
    height: Pixels,
    travel: Pixels,
    max: Pixels,
}

impl Thumb {
    fn new(handle: &ScrollHandle) -> Option<Self> {
        let bounds = handle.bounds();
        let h = bounds.size.height;
        let max = handle.max_offset().height;
        if max <= px(0.) || h <= px(20.) {
            return None;
        }
        let height = (h * (h / (h + max))).max(px(20.));
        let travel = h - height;
        if travel <= px(0.) {
            return None;
        }
        let origin = bounds.origin.y;
        let top = origin + travel * (-handle.offset().y / max).clamp(0., 1.);
        Some(Self {
            origin,
            top,
            height,
            travel,
            max,
        })
    }

    fn grab(&self, y: Pixels) -> f32 {
        let fraction = (y - self.top) / self.height;
        if (0.0..=1.0).contains(&fraction) {
            fraction
        } else {
            0.5
        }
    }

    fn offset(&self, y: Pixels, grab: f32) -> Pixels {
        let fraction = ((y - self.origin - self.height * grab) / self.travel).clamp(0., 1.);
        -self.max * fraction
    }
}

impl Renamer {
    fn state(&self) -> &'static str {
        let s = &self.stats;
        if self.picking {
            "选择文件夹中"
        } else if self.job.is_none() {
            "等待预览"
        } else if s.failed {
            "任务异常中止"
        } else if s.cancelled {
            "已停止"
        } else if self.busy() && self.job.as_ref().unwrap().cancel.load(Relaxed) {
            "正在停止"
        } else if self.busy() && self.applying() {
            "校验并重命名中"
        } else if self.busy() && !s.scanned {
            "正在扫描"
        } else if self.busy() {
            "正在计算哈希"
        } else if s.enumeration_errors > 0 {
            "目录读取不完整"
        } else if self.applying() {
            "执行结束"
        } else {
            "预览完成"
        }
    }

    fn top(&self, cx: &Context<Self>) -> Div {
        let can = !self.busy() && !self.picking;
        let empty = self.config.root.as_os_str().is_empty();
        let path = if empty {
            "拖入文件夹，或按 Ctrl + V 粘贴路径".into()
        } else {
            self.config.root.display().to_string()
        };
        let top = row()
            .px(px(18.))
            .h(px(60.))
            .gap(px(9.))
            .flex_none()
            .child(glyph("\u{e8ac}", 20., WHITE))
            .child(strong("文件重命名", 16.))
            .child(divider())
            .child(
                row()
                    .flex_1()
                    .min_w_0()
                    .gap(px(10.))
                    .child(glyph("\u{e838}", 16., MUTED))
                    .child(
                        label(path, 13., if empty { MUTED } else { FG })
                            .truncate()
                            .flex_1(),
                    ),
            )
            .child(btn(
                cx,
                "browse",
                "选择文件夹…",
                Command::Browse,
                false,
                can,
            ))
            .child(if self.busy() {
                btn(
                    cx,
                    "stop",
                    if self.applying() {
                        "停止执行"
                    } else {
                        "停止扫描"
                    },
                    Command::Stop,
                    true,
                    true,
                )
            } else {
                btn(
                    cx,
                    "preview",
                    "扫描预览",
                    Command::Preview,
                    true,
                    can && !empty,
                )
            })
            .child(btn(
                cx,
                "rename",
                "执行重命名",
                Command::Confirm,
                false,
                self.can_apply(),
            ));
        let mut bar = row()
            .px(px(18.))
            .h(px(48.))
            .gap(px(4.))
            .flex_none()
            .bg(rgb(PANEL))
            .border_y_1()
            .border_color(rgb(SOFT))
            .child(label("算法", 12., MUTED).mr(px(4.)));
        for (id, a) in ["md5", "sha1", "sha256", "sha512", "crc32", "blake"]
            .into_iter()
            .zip(ALGORITHMS)
        {
            bar = bar.child(
                btn(
                    cx,
                    id,
                    a.to_string(),
                    Command::Algorithm(a),
                    self.config.algorithm == a,
                    can,
                )
                .h(px(26.))
                .px(px(8.))
                .text_size(px(12.)),
            );
        }
        let ext = &self.config.extensions;
        let custom = !ext.is_empty() && ext != IMAGES;
        let bar = bar
            .child(divider())
            .child(
                btn(cx, "images", "图片", Command::Pictures, ext == IMAGES, can)
                    .h(px(26.))
                    .px(px(8.)),
            )
            .child(
                btn(cx, "files", "全部", Command::AllFiles, ext.is_empty(), can)
                    .h(px(26.))
                    .px(px(8.)),
            )
            .child(
                btn(
                    cx,
                    "ext",
                    if custom {
                        ext.clone()
                    } else {
                        "自定义".into()
                    },
                    Command::Custom,
                    custom,
                    can,
                )
                .h(px(26.))
                .px(px(8.))
                .max_w(px(105.))
                .truncate(),
            )
            .child(divider())
            .child(
                btn(
                    cx,
                    "recursive",
                    if self.config.recursive {
                        "✓ 子目录"
                    } else {
                        "子目录"
                    },
                    Command::Recursive,
                    self.config.recursive,
                    can,
                )
                .h(px(26.))
                .px(px(8.)),
            )
            .child(spacer())
            .child(
                btn(
                    cx,
                    "io",
                    match self.config.mode {
                        ReadMode::Auto => "自动读取",
                        ReadMode::Steady => "稳速读取",
                        ReadMode::Cached => "缓存读取",
                    },
                    Command::CycleReadMode,
                    false,
                    can,
                )
                .h(px(26.))
                .px(px(8.)),
            )
            .child(divider())
            .child(
                btn(cx, "minus", "−", Command::Threads(-1), false, can)
                    .w(px(25.))
                    .h(px(26.)),
            )
            .child(
                btn(
                    cx,
                    "threads",
                    format!(
                        "{}{} 线程",
                        if self.automatic { "自动 · " } else { "" },
                        self.config.threads
                    ),
                    Command::Threads(0),
                    false,
                    can,
                )
                .h(px(26.))
                .px(px(7.))
                .text_size(px(12.)),
            )
            .child(
                btn(cx, "plus", "+", Command::Threads(1), false, can)
                    .w(px(25.))
                    .h(px(26.)),
            );
        col().flex_none().child(top).child(bar)
    }

    fn empty(&self, cx: &Context<Self>) -> Div {
        let ready = self.job.is_none();
        let configured = ready && !self.config.root.as_os_str().is_empty();
        let title = if configured {
            "准备生成重命名预览"
        } else if ready {
            "选择要重命名的文件夹"
        } else if self.busy() {
            "正在读取文件…"
        } else if self.stats.enumeration_errors > 0 {
            "无法完整读取目录"
        } else if self.stats.cancelled {
            "扫描已停止"
        } else {
            "没有匹配的文件"
        };
        col()
            .flex_1()
            .items_center()
            .justify_center()
            .gap(px(12.))
            .child(mark().mb(px(12.)))
            .child(strong(title, 21.))
            .child(label(
                if ready {
                    "先预览新文件名，确认后再执行重命名"
                } else if self.busy() {
                    "正在生成预览"
                } else {
                    "请检查目录权限、文件类型和子目录设置"
                },
                13.,
                MUTED,
            ))
            .when(!self.busy(), |d| {
                d.child(
                    btn(
                        cx,
                        "choose",
                        if configured {
                            "扫描预览"
                        } else {
                            "选择文件夹…"
                        },
                        if configured {
                            Command::Preview
                        } else {
                            Command::Browse
                        },
                        true,
                        !self.picking,
                    )
                    .mt(px(14.))
                    .h(px(36.))
                    .px(px(22.)),
                )
                .child(label("支持拖放文件夹   ·   Ctrl + O", 12., FAINT).mt(px(3.)))
            })
    }

    fn table(&self, cx: &mut Context<Self>) -> Div {
        let s = &self.stats;
        let n = if self.filter == Filter::All {
            s.indexed
        } else {
            self.indices.len()
        };
        let mut head = row()
            .h(px(52.))
            .flex_none()
            .gap(px(6.))
            .px(px(15.))
            .child(strong(
                if self.applying() {
                    "重命名结果"
                } else {
                    "重命名预览"
                },
                15.,
            ))
            .child(spacer());
        for (id, name, f, qty) in [
            ("all", "全部", Filter::All, s.indexed),
            ("todo", "待处理", Filter::Ready, s.ready),
            (
                "done",
                if self.applying() {
                    "完成或未变"
                } else {
                    "无需更改"
                },
                Filter::Done,
                s.same + s.renamed,
            ),
            (
                "issues",
                "冲突与失败",
                Filter::Issues,
                s.conflicts + s.errors,
            ),
        ] {
            head = head.child(
                btn(
                    cx,
                    id,
                    format!("{name}  {}", count(qty)),
                    Command::Filter(f),
                    false,
                    s.done || f == Filter::All,
                )
                .h(px(26.))
                .text_size(px(12.))
                .px(px(8.))
                .when(self.filter == f, |d| {
                    d.bg(rgb(HOVER)).border_color(rgb(HOVER))
                }),
            );
        }
        let mut body = panel()
            .flex_1()
            .min_w_0()
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|app, e: &MouseDownEvent, _, cx| {
                    app.show_menu(e.position, None, cx);
                }),
            )
            .child(head);
        if s.indexed == 0 {
            return body.child(self.empty(cx));
        }
        body = body.child(
            row()
                .h(px(31.))
                .flex_none()
                .bg(rgb(RAISED))
                .px(px(16.))
                .gap(px(12.))
                .child(label("原文件名", 12., MUTED).w(relative(0.30)).flex_none())
                .child(div().w(px(14.)))
                .child(label("目标文件名", 12., MUTED).flex_1())
                .child(label("大小", 12., MUTED).w(px(86.)).text_right())
                .child(label("状态", 12., MUTED).w(px(80.)).text_right()),
        );
        if n == 0 {
            return body.child(row().flex_1().justify_center().child(label(
                "此分类暂无文件",
                14.,
                MUTED,
            )));
        }
        let list = uniform_list(
            "rows",
            n,
            cx.processor(|app, range: std::ops::Range<usize>, _, cx| {
                let Some(job) = &app.job else { return vec![] };
                let r = job.report.lock().unwrap();
                range
                    .filter_map(|pos| {
                        let i = if app.filter == Filter::All {
                            pos
                        } else {
                            *app.indices.get(pos)?
                        };
                        let item = r.rows.get(i)?;
                        let selected = app.selected == Some(i);
                        Some(
                            row()
                                .id(i)
                                .w_full()
                                .h(px(32.))
                                .px(px(16.))
                                .gap(px(12.))
                                .border_b_1()
                                .border_color(rgb(SOFT))
                                .bg(rgb(if selected { HOVER } else { PANEL }))
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(RAISED)))
                                .on_mouse_down(
                                    MouseButton::Right,
                                    cx.listener(move |app, e: &MouseDownEvent, _, cx| {
                                        app.show_menu(e.position, Some(i), cx);
                                    }),
                                )
                                .on_click(
                                    cx.listener(move |app, _, _, cx| {
                                        app.act(Command::Select(i), cx)
                                    }),
                                )
                                .child(
                                    label(
                                        item.path
                                            .file_name()
                                            .unwrap_or_default()
                                            .to_string_lossy()
                                            .into_owned(),
                                        13.,
                                        FG,
                                    )
                                    .w(relative(0.30))
                                    .flex_none()
                                    .truncate(),
                                )
                                .child(glyph("\u{e72a}", 13., FAINT).w(px(14.)))
                                .child(
                                    label(item.target.to_string_lossy().into_owned(), 12., FG)
                                        .font_family("Consolas")
                                        .flex_1()
                                        .min_w_0()
                                        .truncate(),
                                )
                                .child(label(volume(item.size), 12., MUTED).w(px(86.)).text_right())
                                .child(
                                    label(
                                        status(item.status),
                                        12.,
                                        if item.status == Status::Ready {
                                            MUTED
                                        } else {
                                            WHITE
                                        },
                                    )
                                    .w(px(80.))
                                    .text_right(),
                                ),
                        )
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .track_scroll(self.scroll.clone())
        .size_full();
        let rail = self.scrollbar(cx);
        body = body.child(div().relative().flex_1().min_h_0().child(list).child(rail));
        if let (Some(i), Some(job)) = (self.selected, &self.job) {
            let r = job.report.lock().unwrap();
            if let Some(item) = r.rows.get(i) {
                body = body.child(
                    row()
                        .h(px(74.))
                        .px(px(16.))
                        .flex_none()
                        .gap(px(14.))
                        .bg(rgb(BG))
                        .child(
                            col()
                                .flex_1()
                                .min_w_0()
                                .gap(px(5.))
                                .child(
                                    label(current_path(item).display().to_string(), 12., MUTED)
                                        .truncate(),
                                )
                                .child(
                                    label(item.target.to_string_lossy().into_owned(), 13., FG)
                                        .font_family("Consolas")
                                        .truncate(),
                                ),
                        )
                        .child(btn(
                            cx,
                            "copy",
                            "复制新名称",
                            Command::RowAction(RowAction::CopyTarget),
                            false,
                            !item.target.is_empty(),
                        )),
                );
            }
        }
        body
    }

    fn drag_thumb(&self, y: Pixels, cx: &mut Context<Self>) {
        let Some(grab) = self.thumb_grab else { return };
        let handle = self.scroll.0.borrow().base_handle.clone();
        if let Some(thumb) = Thumb::new(&handle) {
            handle.set_offset(point(px(0.), thumb.offset(y, grab)));
        }
        cx.notify();
    }

    fn scrollbar(&self, cx: &Context<Self>) -> impl IntoElement {
        let handle = self.scroll.0.borrow().base_handle.clone();
        let grabbed = self.thumb_grab.is_some();
        let moved = cx.listener(|app, e: &MouseMoveEvent, _, cx| {
            if e.dragging() {
                app.drag_thumb(e.position.y, cx);
            } else if app.thumb_grab.take().is_some() {
                cx.notify();
            }
        });
        let released = cx.listener(|app, e: &MouseUpEvent, _, cx| {
            app.drag_thumb(e.position.y, cx);
            app.thumb_grab = None;
        });
        div()
            .id("rail")
            .absolute()
            .right_0()
            .top_0()
            .bottom_0()
            .w(px(12.))
            .block_mouse_except_scroll()
            .hover(|d| d.bg(rgba(0xffffff0a)))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|app, e: &MouseDownEvent, _, cx| {
                    let handle = app.scroll.0.borrow().base_handle.clone();
                    if let Some(thumb) = Thumb::new(&handle) {
                        let grab = thumb.grab(e.position.y);
                        app.thumb_grab = Some(grab);
                        handle.set_offset(point(px(0.), thumb.offset(e.position.y, grab)));
                        cx.stop_propagation();
                        cx.notify();
                    }
                }),
            )
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| {
                        // GPUI captures the mouse on Windows. Listen outside the rail's hitbox
                        // and install before the press so an immediate release isn't missed.
                        window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
                            if phase == DispatchPhase::Capture && (grabbed || e.dragging()) {
                                moved(e, window, cx);
                            }
                        });
                        window.on_mouse_event(move |e: &MouseUpEvent, phase, window, cx| {
                            if phase == DispatchPhase::Capture && e.button == MouseButton::Left {
                                released(e, window, cx);
                            }
                        });
                        if let Some(thumb) = Thumb::new(&handle) {
                            let rect = Bounds::new(
                                point(bounds.origin.x + px(3.), thumb.top),
                                size(px(6.), thumb.height),
                            );
                            let color = if grabbed { MUTED } else { 0x656568 };
                            window.paint_quad(fill(rect, rgb(color)).corner_radii(px(3.)));
                        }
                    },
                )
                .size_full(),
            )
    }

    fn context_menu(&self, menu: ContextMenu, cx: &Context<Self>) -> impl IntoElement {
        let mut popup = panel()
            .id("context-menu")
            .occlude()
            .w(px(238.))
            .bg(rgb(RAISED))
            .border_color(rgb(HOVER))
            .shadow_lg()
            .p(px(6.))
            .on_mouse_down_out(cx.listener(|app, _, _, cx| {
                app.menu = None;
                cx.notify();
            }));
        let item = |id: &'static str,
                    title: &'static str,
                    hint: &'static str,
                    action: Command,
                    enabled: bool| {
            row()
                .id(id)
                .h(px(30.))
                .px(px(10.))
                .rounded(px(6.))
                .child(label(title, 13., FG))
                .child(spacer())
                .child(label(hint, 12., MUTED))
                .when(!enabled, |d| d.opacity(0.42))
                .when(enabled, |d| {
                    d.cursor_pointer()
                        .hover(|s| s.bg(rgb(HOVER)))
                        .on_click(cx.listener(move |app, _, _, cx| app.act(action, cx)))
                })
        };
        if let (Some(i), Some(job)) = (menu.row, &self.job) {
            use RowAction::*;
            let r = job.report.lock().unwrap();
            if let Some(entry) = r.rows.get(i) {
                for (id, title, hint, action) in [
                    ("open", "打开文件", "", Open),
                    ("reveal", "在资源管理器中显示", "", Reveal),
                    ("name", "复制原文件名", "", CopyName),
                    ("target", "复制目标文件名", "Ctrl + C", CopyTarget),
                    ("hash", "复制哈希值", "", CopyHash),
                    ("path", "复制文件路径", "", CopyPath),
                ] {
                    if matches!(action, CopyName) {
                        popup = popup.child(div().h(px(1.)).mx(px(6.)).my(px(4.)).bg(rgb(HOVER)));
                    }
                    popup = popup.child(item(
                        id,
                        title,
                        hint,
                        Command::RowAction(action),
                        action.enabled(entry, self.applying() && self.busy()),
                    ));
                }
            }
        } else {
            popup = popup
                .child(item(
                    "browse-menu",
                    "选择文件夹…",
                    "Ctrl + O",
                    Command::Browse,
                    !self.busy(),
                ))
                .child(item(
                    "refresh-menu",
                    "重新扫描",
                    "F5",
                    Command::Preview,
                    !self.busy() && !self.config.root.as_os_str().is_empty(),
                ));
        }
        anchored().position(menu.position).child(popup)
    }

    fn sidebar(&self, compact: bool) -> Div {
        let s = &self.stats;
        let progress = if s.total == 0 || !s.scanned {
            0.
        } else {
            s.completed as f32 / s.total as f32
        };
        let mut graph = row()
            .w_full()
            .h(px(66.))
            .items_end()
            .gap(px(2.))
            .overflow_hidden();
        let high = s.history.iter().copied().fold(1., f64::max);
        for i in 0..64 {
            let val = (i + s.history.len())
                .checked_sub(64)
                .and_then(|p| s.history.get(p));
            let h = val.map_or(2., |v| (*v / high * 64.).max(2.) as f32);
            graph = graph.child(div().flex_1().h(px(h)).bg(rgb(if val.is_some() {
                FG
            } else {
                HOVER
            })));
        }
        let metric = |name: &'static str, value: String| {
            col()
                .gap(px(4.))
                .flex_1()
                .child(label(name, 12., MUTED))
                .child(strong(value, 17.))
        };
        let millis = |t: Option<Duration>| {
            t.map_or_else(
                || "—".into(),
                |t| format!("{:.1} ms", t.as_secs_f64() * 1000.),
            )
        };
        let meter = panel()
            .flex_none()
            .p(px(if compact { 13. } else { 18. }))
            .gap(px(if compact { 8. } else { 14. }))
            .child(
                row()
                    .justify_between()
                    .child(strong("处理进度", 15.))
                    .child(label(self.state(), 12., MUTED)),
            )
            .child(
                row()
                    .items_baseline()
                    .gap(px(8.))
                    .child(strong(count(s.completed), 32.).font_family("Segoe UI"))
                    .child(label(format!("/  {} 个文件", count(s.total)), 13., MUTED)),
            )
            .child(
                div()
                    .h(px(4.))
                    .w_full()
                    .bg(rgb(HOVER))
                    .rounded_full()
                    .overflow_hidden()
                    .child(
                        div()
                            .bg(rgb(WHITE))
                            .h_full()
                            .w(relative(progress.clamp(0., 1.))),
                    ),
            )
            .child(
                row()
                    .child(metric("已读取", volume(s.bytes)))
                    .child(metric("耗时", format!("{:.2} s", s.elapsed))),
            )
            .child(div().h(px(1.)).w_full().bg(rgb(LINE)))
            .child(
                row()
                    .child(metric(
                        if s.done {
                            "平均文件 / 秒"
                        } else {
                            "文件 / 秒"
                        },
                        count(s.rate.round() as usize),
                    ))
                    .child(metric(
                        if s.done {
                            "平均 MiB / 秒"
                        } else {
                            "MiB / 秒"
                        },
                        format!("{:.1}", s.speed),
                    )),
            )
            .when(!compact && s.history.len() >= 8, |d| d.child(graph))
            .when(!self.applying() && (!compact || s.done), |d| {
                d.child(div().h(px(1.)).w_full().bg(rgb(LINE))).child(
                    row()
                        .child(metric("首项结果", millis(s.first)))
                        .child(metric("目录枚举", millis(s.scan))),
                )
            });
        let mut types = panel()
            .flex_1()
            .min_h_0()
            .p(px(if compact { 13. } else { 18. }))
            .gap(px(if compact { 8. } else { 12. }))
            .child(
                row()
                    .justify_between()
                    .child(strong("文件类型", 15.))
                    .child(label("按大小排序", 12., MUTED)),
            );
        if s.types.is_empty() {
            types = types.child(
                col()
                    .flex_1()
                    .items_center()
                    .justify_center()
                    .gap(px(12.))
                    .child(glyph("\u{e9d2}", 26., FAINT))
                    .child(label("扫描后显示类型分布", 13., MUTED)),
            );
        } else {
            let mut list: Vec<_> = s.types.iter().collect();
            list.sort_unstable_by_key(|(name, (_, bytes))| (std::cmp::Reverse(*bytes), *name));
            let total = list.iter().map(|v| v.1.1).sum::<u64>().max(1);
            let mut bar = row()
                .w_full()
                .flex_none()
                .h(px(18.))
                .rounded(px(3.))
                .overflow_hidden()
                .bg(rgb(HOVER));
            let mut legend = col().id("types").flex_1().min_h_0().overflow_y_scroll();
            for (i, (ext, (qty, bytes))) in list.iter().enumerate() {
                let color = RANK.get(i).copied().unwrap_or(0x67676c);
                if i < 6 {
                    bar = bar.child(
                        div()
                            .h_full()
                            .flex_none()
                            .w(relative(*bytes as f32 / total as f32))
                            .bg(rgb(color)),
                    );
                }
                if i < 64 {
                    legend = legend.child(
                        row()
                            .h(px(29.))
                            .flex_none()
                            .border_b_1()
                            .border_color(rgb(SOFT))
                            .gap(px(8.))
                            .child(div().size(px(9.)).bg(rgb(color)).rounded(px(2.)))
                            .child(label((*ext).clone(), 12., FG).flex_1().truncate())
                            .child(label(count(*qty), 12., MUTED))
                            .child(label(volume(*bytes), 12., FG).w(px(85.)).text_right()),
                    );
                }
            }
            types = types.child(bar).child(legend);
        }
        col()
            .w(px(310.))
            .flex_none()
            .gap(px(10.))
            .child(meter)
            .child(types)
    }

    fn modal(&self, cx: &Context<Self>) -> Div {
        let edit = self.editing.is_some();
        let mut dialog = panel()
            .w(px(480.))
            .p(px(24.))
            .gap(px(16.))
            .shadow_lg()
            .child(strong(
                if edit {
                    "自定义扩展名".into()
                } else {
                    format!("确认重命名 {} 个文件？", count(self.stats.ready))
                },
                18.,
            ));
        if let Some(value) = &self.editing {
            dialog = dialog
                .child(label(
                    "输入扩展名，用逗号分隔，例如 jpg,png,webp",
                    13.,
                    MUTED,
                ))
                .child(
                    label(format!("{value}│"), 15., WHITE)
                        .p(px(12.))
                        .bg(rgb(BG))
                        .rounded(px(6.))
                        .truncate(),
                );
        } else {
            dialog=dialog.child(label(self.config.root.display().to_string(),13.,MUTED).truncate())
                .child(div().text_size(px(14.)).line_height(px(24.)).child("原文件名将被替换，无法自动撤销。执行前会重新校验内容，遇到同名目标或文件变化时跳过。中途停止会保留已完成的更改。"));
        }
        row()
            .absolute()
            .inset_0()
            .occlude()
            .justify_center()
            .bg(rgba(0x0000009a))
            .child(
                dialog.child(
                    row()
                        .justify_end()
                        .gap(px(10.))
                        .child(btn(cx, "dismiss", "取消", Command::Dismiss, false, true))
                        .child(btn(
                            cx,
                            "accept",
                            if edit { "应用" } else { "确认重命名" },
                            Command::Apply,
                            true,
                            self.editing
                                .as_ref()
                                .is_none_or(|s| s.contains(char::is_alphanumeric)),
                        )),
                ),
            )
    }
}

impl Render for Renamer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = &self.stats;
        let note = if !self.message.is_empty() {
            self.message.clone()
        } else if s.enumeration_errors > 0 {
            format!("{} 处目录或条目无法读取，已禁止执行", s.enumeration_errors)
        } else if self.applying() {
            format!("已重命名 {} 个，未处理 {} 个", s.renamed, s.ready)
        } else if s.links > 0 {
            format!("已跳过 {} 个链接或重解析点", s.links)
        } else {
            match self.config.mode {
                ReadMode::Auto => "自动读取  ·  根据可用内存混合使用缓存和直接读取",
                ReadMode::Steady => "稳速读取  ·  64 KiB 起优先直接读取",
                ReadMode::Cached => "缓存读取  ·  使用系统文件缓存",
            }
            .into()
        };
        let footer = row()
            .h(px(30.))
            .px(px(18.))
            .gap(px(10.))
            .flex_none()
            .border_t_1()
            .border_color(rgb(LINE))
            .child(glyph(
                if self.applying() {
                    "\u{e8ac}"
                } else {
                    "\u{e72e}"
                },
                12.,
                MUTED,
            ))
            .child(label(
                if self.applying() {
                    "执行记录"
                } else {
                    "只读预览"
                },
                12.,
                FG,
            ))
            .child(divider())
            .child(label(note, 12., MUTED).flex_1().truncate())
            .child(label(
                "F5  重新扫描      Esc  停止      Ctrl + C  复制新名称",
                12.,
                MUTED,
            ));
        col()
            .relative()
            .size_full()
            .track_focus(&self.focus)
            .font_family("Microsoft YaHei UI")
            .text_size(px(13.))
            .text_color(rgb(FG))
            .bg(rgb(BG))
            .overflow_hidden()
            .on_key_down(cx.listener(Self::key))
            .when_some(self.menu, |d, _| {
                d.on_scroll_wheel(cx.listener(|app, _, _, cx| {
                    app.menu = None;
                    cx.notify();
                }))
            })
            .on_drop(cx.listener(|app, paths: &ExternalPaths, _, cx| {
                if let Some(p) = paths.paths().first() {
                    app.choose(p.clone(), cx)
                }
            }))
            .drag_over::<ExternalPaths>(|d, _, _, _| d.border_2().border_color(rgb(WHITE)))
            .child(self.top(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .gap(px(10.))
                    .p(px(12.))
                    .child(self.table(cx))
                    .child(self.sidebar(window.viewport_size().height < px(740.))),
            )
            .child(footer)
            .when_some(self.menu, |d, menu| d.child(self.context_menu(menu, cx)))
            .when(self.confirming || self.editing.is_some(), |d| {
                d.child(self.modal(cx))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{Thumb, px};

    #[test]
    fn dragging_keeps_grab_position_and_clamps_at_both_ends() {
        let thumb = Thumb {
            origin: px(100.),
            top: px(150.),
            height: px(40.),
            travel: px(200.),
            max: px(1000.),
        };
        let grab = thumb.grab(px(155.));
        assert_eq!(thumb.offset(px(155.), grab), px(-250.));
        assert_eq!(thumb.offset(px(205.), grab), px(-500.));
        assert_eq!(thumb.offset(px(-25.), grab), px(0.));
        assert_eq!(thumb.offset(px(800.), grab), px(-1000.));
        assert_eq!(thumb.grab(px(250.)), 0.5);
    }
}
