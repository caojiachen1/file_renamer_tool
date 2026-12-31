//! Context menu for the file preview. Pass stable item ids and window coordinates.
use gpui::{prelude::*, *};

const WIDTH: f32 = 238.;
const ROW: f32 = 27.;
const PAD: f32 = 6.;
const SEPARATOR: f32 = 9.;
const FAINT: u32 = 0x6c6c70;

pub struct Menu {
    body: Stateful<Div>,
    height: f32,
    hovered: Entity<Option<&'static str>>,
    active: Option<&'static str>,
}

impl Menu {
    pub fn new(
        window: &mut Window,
        cx: &mut App,
        dismiss: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        // Text color is resolved during layout. Make the entire row use the same
        // hover state before shaping its label and shortcut.
        let hovered = window.use_state(cx, |_, _| None::<&'static str>);
        let active = *hovered.read(cx);
        let body = div()
            .id("context-menu")
            .occlude()
            .flex()
            .flex_col()
            .w(px(WIDTH))
            .p(px(PAD))
            .rounded(px(10.))
            .bg(rgb(0x2d2d2e))
            .border_1()
            .border_color(rgb(0x3a3a3a))
            .shadow(vec![BoxShadow {
                offset: point(px(0.), px(6.)),
                blur_radius: px(18.),
                spread_radius: px(0.),
                color: rgba(0x00000078).into(),
            }])
            .on_mouse_down_out(dismiss);
        Self {
            body,
            hovered,
            active,
            height: 2. * (PAD + 1.),
        }
    }

    pub fn item(
        mut self,
        id: &'static str,
        title: &'static str,
        hint: &'static str,
        enabled: bool,
        click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        let hot = enabled && self.active == Some(id);
        let hovered = self.hovered.clone();
        let item = div()
            .id(id)
            .flex()
            .flex_none()
            .items_center()
            .h(px(ROW))
            .pl(px(10.))
            .pr(px(8.))
            .rounded(px(6.))
            .whitespace_nowrap()
            .font_family("DengXian")
            .text_size(px(12.5))
            .text_color(rgb(if enabled { 0xe8e8ea } else { FAINT }))
            .when(hot, |s| s.bg(rgb(0xffffff)).text_color(rgb(0x121212)))
            .when(enabled, |row| {
                row.cursor_pointer()
                    .on_hover(move |inside, window, cx| {
                        hovered.update(cx, |value, _| {
                            if *inside {
                                *value = Some(id);
                            } else if *value == Some(id) {
                                *value = None;
                            }
                        });
                        window.refresh();
                    })
                    .on_click(click)
            })
            .child(div().flex_1().min_w_0().truncate().child(title))
            .when(!hint.is_empty(), |row| {
                row.child(
                    div()
                        .flex_none()
                        .ml(px(8.))
                        .font_family("Segoe UI")
                        .text_size(px(11.))
                        .text_color(rgb(if hot { 0x606060 } else { FAINT }))
                        .child(hint),
                )
            });
        self.body = self.body.child(item);
        self.height += ROW;
        self
    }

    pub fn separator(mut self) -> Self {
        self.body = self.body.child(
            div()
                .flex_none()
                .h(px(1.))
                .mx(px(6.))
                .my(px((SEPARATOR - 1.) / 2.))
                .bg(rgb(0x363638)),
        );
        self.height += SEPARATOR;
        self
    }

    pub fn show(self, at: Point<Pixels>, viewport: Size<Pixels>) -> impl IntoElement {
        let position = fit(at, viewport, px(self.height));
        anchored().position(position).child(self.body)
    }
}

fn fit(at: Point<Pixels>, viewport: Size<Pixels>, height: Pixels) -> Point<Pixels> {
    let x = at.x.min(viewport.width - px(WIDTH + 4.)).max(px(2.));
    let y = if at.y + height > viewport.height - px(4.) {
        (at.y - height).max(px(2.))
    } else {
        at.y
    };
    point(x, y)
}

#[cfg(test)]
mod tests {
    use super::{fit, point, px, size};

    #[test]
    fn menu_shifts_left_and_opens_up_at_window_edges() {
        let viewport = size(px(1040.), px(640.));
        let at = point(px(100.), px(120.));
        assert_eq!(fit(at, viewport, px(185.)), at);
        assert_eq!(
            fit(point(px(1020.), px(620.)), viewport, px(185.)),
            point(px(798.), px(435.))
        );
    }
}
