#ifndef __AM_NATIVE_GFX_H__
#define __AM_NATIVE_GFX_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "animac.h"

#include "graphics.h"


////////////////////////////////////////////////////////////////////////////
//  Native Library : Gfx
//
//  将 Nano 图形层（Nano_GFX）封装为灵机（Animac）本地库，供 Scheme 程序
//  直接绘图。宿主须在创建解释器运行时后、加载进程前调用
//  am_native_gfx_bind() 绑定目标帧缓冲；未绑定时所有绘图函数报运行时错误。
//
//  Scheme 侧用法：源码中声明 (native Gfx) 后以 Gfx.函数名 调用。
//
//  栈纪律（上游本地库契约 N1/N2）：值型函数（width/height）压 1 个结果值；
//  语句型函数（clear/set_pixel/draw_*/fill_*/refresh）弹完参数后压 1 个 #undefined。
//  两者都恰好向操作数栈留下 1 个值，因此语句型调用也可出现在需要值的位置
//  （其值为 #undefined）；编译器在语句位置会自动将其弹出。
////////////////////////////////////////////////////////////////////////////

// 由本文件定义
extern const am_native_lib_entry_t am_native_Gfx_lib;

// 绑定绘图目标帧缓冲（传 NULL 解除绑定）。宿主在解释器进程运行期间
// 必须保证 gfx 指向有效的、已完成 gfx_init 的 Nano_GFX。
void am_native_gfx_bind(Nano_GFX *gfx);

// 取当前绑定的绘图目标（未绑定时返回 NULL）。供**其它**本地库的绘图后端使用
// （例如 (native Glass) 的逐像素内层循环需要直接写帧缓冲）。
Nano_GFX *am_native_gfx_get(void);

// 复位「绘制设置」（字模 → 默认 12px 抗锯齿，裁剪 → 整屏）。
// 宿主每次**冷启动**一个灵机 App（新建解释器运行时）时调用；与 am_native_gfx_bind
// 分工明确：bind 管「画到哪」（宿主全局），reset 管「怎么画」（每个 App 一份）。
// 不调用的话上一 App 的 (Gfx.set_font 0) / (Gfx.set_clip ...) 会被下一个 App 继承
// （见 ui_scheme_app.c 的冷启动复位块与 doc/AGENTS.md 的 2026-11-14 字体串扰条目）。
void am_native_gfx_reset(void);

// (Gfx.width) : Number —— 画布宽度（像素）
int32_t am_native_Gfx_width(am_runtime_t *rt, am_process_t *proc);

// (Gfx.height) : Number —— 画布高度（像素）
int32_t am_native_Gfx_height(am_runtime_t *rt, am_process_t *proc);

// (Gfx.clear) : #undefined —— 清屏为黑
int32_t am_native_Gfx_clear(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_white) : #undefined —— 清屏为白
int32_t am_native_Gfx_fill_white(am_runtime_t *rt, am_process_t *proc);

// (Gfx.set_pixel x:Number y:Number r:Number g:Number b:Number) : #undefined
// —— 直写像素颜色（自动越界裁剪）
int32_t am_native_Gfx_set_pixel(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_point x:Number y:Number r:Number g:Number b:Number) : #undefined
// —— 画点（置色语义，同 mode 1）
int32_t am_native_Gfx_draw_point(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_line x1:Number y1:Number x2:Number y2:Number r:Number g:Number b:Number) : #undefined
// —— 画线段
int32_t am_native_Gfx_draw_line(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_line_aa x1:Number y1:Number x2:Number y2:Number width:Number r:Number g:Number b:Number) : #undefined
//   加色混合（深底"发光"笔画；**浅底请用下面的 draw_line_aa_mode ... 1**）
// (Gfx.draw_line_aa_mode x1 y1 x2 y2 width r g b mode:Number) : #undefined
//   显式混合方式：1 = 按覆盖率不透明混合（浅底墨迹），3 = 加色，>=4 = 定值 alpha
// —— 抗锯齿直线（吴小林算法，= C 版 gfx_draw_line_anti_aliasing）。端点/线宽按浮点取，
//    不做取整（抗锯齿的意义就在亚像素端点）。两个入口的差别只在混合方式，见上两行。
int32_t am_native_Gfx_draw_line_aa(am_runtime_t *rt, am_process_t *proc);
int32_t am_native_Gfx_draw_line_aa_mode(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_rect x:Number y:Number w:Number h:Number r:Number g:Number b:Number) : #undefined
// —— 实心矩形
int32_t am_native_Gfx_fill_rect(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_rect x:Number y:Number w:Number h:Number r:Number g:Number b:Number) : #undefined
// —— 空心矩形（1px 边框）
int32_t am_native_Gfx_draw_rect(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_circle cx:Number cy:Number r:Number rr:Number gg:Number bb:Number) : #undefined
// —— 空心圆
int32_t am_native_Gfx_draw_circle(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_circle cx:Number cy:Number r:Number rr:Number gg:Number bb:Number) : #undefined
// —— 实心圆
int32_t am_native_Gfx_fill_circle(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_circle_aa cx:Number cy:Number r:Number rr:Number gg:Number bb:Number mode:Number)
//   : #undefined —— **边缘抗锯齿**的实心圆。与 C 参考实现（ui_musicbox.c 的
//   musicbox_fill_circle）同一算法：以 r 为四角半径画 2r×2r 圆角矩形，角部 8×8 子采样
//   覆盖率混合（graphics.c 的 gfx_draw_rounded_rectangle）。Gfx.fill_circle 是逐点
//   x²+y² 判定、边缘硬锯齿，故圆形按钮/状态指示灯/进度条拇指一律用它。
//   mode 同其它绘图过程：1=置色，>=4=定值 alpha（例如拇指光晕用 40）。
int32_t am_native_Gfx_fill_circle_aa(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_dot_aa cx:Number cy:Number r:Number rr:Number gg:Number bb:Number) : #undefined
// —— **抗锯齿实心圆**，加色混合。与 (Gfx.fill_circle_aa) 的区别有三条：
//    ① 圆心/半径按**浮点**收（底层 = gfx_fill_dot_anti_aliasing），亚像素位移不被量化；
//    ② 边缘是 1px 解析覆盖率（cov = clamp(r+0.5−d,0,1)），半径 0.5~2px 时就是软边小点，
//       不是"以 r 为四角半径的 2r×2r 方块"；
//    ③ 便宜：覆盖 π(r+1)² 像素、无角部 8×8 超采样 —— 粒子/指示灯这类高频图元用它。
// (Gfx.fill_dot_aa_mode cx cy r rr gg bb mode:Number) : #undefined
//   显式混合方式：1 = 按覆盖率不透明混合（浅底墨迹）3 = 加色（深底发光）>=4 = 定值 alpha。
int32_t am_native_Gfx_fill_dot_aa(am_runtime_t *rt, am_process_t *proc);
int32_t am_native_Gfx_fill_dot_aa_mode(am_runtime_t *rt, am_process_t *proc);

// (Gfx.fill_glow_aa cx cy r rr gg bb gain:Number) : #undefined
// —— 柔和光斑：强度按 (1−(d/R)²)² 衰减（中心平顶、边缘平滑到 0），只用乘加。
//    一次调用即可取代"两层同心 alpha 圆（R / 0.58R，alpha 26/50）逼近高斯"的辉光，
//    而且没有超采样台阶。gain 是强度倍率（典型 0.1~0.5，可再乘粒子亮度）。
//    **alpha 混合**：重叠再多次也只收敛到前景色 —— 密集粒子场（几百颗光晕重叠）用它。
// (Gfx.fill_glow_aa_add cx cy r rr gg bb gain) : #undefined
//    同上但走**加色**：只适合稀疏发光体（暗底上的几颗星），重叠多会过曝成白。
//    典型搭配：(Gfx.fill_dot_aa x y 1.2 r g b) + (Gfx.fill_glow_aa x y 6.5 r g b 0.3)。
int32_t am_native_Gfx_fill_glow_aa(am_runtime_t *rt, am_process_t *proc);
int32_t am_native_Gfx_fill_glow_aa_add(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_triangle x1 y1 x2 y2 x3 y3 aa r g b mode) : #undefined
// —— 实心三角形（= C 版 gfx_draw_triangle，扫描线填充，顶点顺序任意）。
//   用途：播放/上一首/下一首这类矢量图标（C 版音乐盒即用法）。
//   顶点坐标先钳到 ≥0（底层对负坐标不安全：无符号比较会整块丢弃），底边越界由底层裁剪。
//   aa 参数保留但底层当前未使用（同 C 版）。
int32_t am_native_Gfx_draw_triangle(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_text str:String x:Number y:Number r:Number g:Number b:Number) : #undefined
// —— 绘制一行文本（12px 平滑字模；(x,y) 为行框左上角）
int32_t am_native_Gfx_draw_text(am_runtime_t *rt, am_process_t *proc);

// (Gfx.set_font id:Number) : Boolean —— 选择 Gfx.draw_text 使用的字模：
//   0 = 12px 二值点阵（GFX_FONT_BITMAP_12）、1 = 12px 抗锯齿（默认）、2 = 16px 抗锯齿。
//   字模决定**行高与字符步进**，切换后调用方应按 (Gfx.font_info id) 重新排版。
//   非法 id 返回 #f（软失败）。
int32_t am_native_Gfx_set_font(am_runtime_t *rt, am_process_t *proc);

// (Gfx.get_font) : Number —— 当前 Gfx.draw_text 使用的字模 id（0/1/2）。只读。
//   用于 App 自检与回归台断言「跨 App 不串扰」。
int32_t am_native_Gfx_get_font(am_runtime_t *rt, am_process_t *proc);

// (Gfx.font_info id:Number) : List | #null —— 该字模的 (半角步进 全角步进 行高 基线)；
//   id 非法返回 #null。排版端用它算折行宽度与行高。
int32_t am_native_Gfx_font_info(am_runtime_t *rt, am_process_t *proc);

// (Gfx.glyph_metrics font:Number cp:Number) : List | #null
// —— 单字形度量 `(步进 基线上高 基线下深 位图宽 左侧留白)`，均为**字模单位**
//    （12px 字模 em = 12，16px 字模 em = 16；排版端按 em/native 缩放）。
//    缺字时位图宽为 0、第 1 项为回退字符步进——数学排版模块据此改用矢量符号表
//    （\partial、\nabla、\Rightarrow 等本字模没有的字形由 Scheme 侧用线段绘制）。
int32_t am_native_Gfx_glyph_metrics(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_glyph font:Number cp:Number penx baseliney em sx sy shear bold r g b) : Number
// —— 以 (penx,baseliney) 为笔位/基线绘制一个**可缩放字形**，返回笔位步进（px）。
//    em 为目标字号（px）；sx/sy 为相对该字模原生尺寸的横/纵拉伸（1 = 不变）；
//    shear 为切变（0 = 正体，0.2 ≈ 数学斜体）；bold 非 0 时右移 0.5px 再描一次加粗。
//    缺字返回 0 且不绘制（软失败）。底层为 2×2 超采样 + 双线性重采样，
//    像素不进解释器堆；实现为 graphics.h 的 gfx_font_draw_glyph_scaled。
//    用途：数学公式排版（app/lib/tex_*.scm）需要 TeX 的 D/T/S/SS 四级字号、
//    斜体变量与按高度拉伸的定界符，而 GUI 只有 12/16px 两套固定字号。
int32_t am_native_Gfx_draw_glyph(am_runtime_t *rt, am_process_t *proc);

// (Gfx.set_clip x y w h) : #undefined —— 设直裁剪矩形（公式视口滚动/缩放时用）
int32_t am_native_Gfx_set_clip(am_runtime_t *rt, am_process_t *proc);

// (Gfx.reset_clip) : #undefined —— 恢复整屏裁剪矩形
int32_t am_native_Gfx_reset_clip(am_runtime_t *rt, am_process_t *proc);

// (Gfx.get_pixel x:Number y:Number) : List | #null
// —— 读**帧缓冲**某像素，返回 (r g b)（0..255 三元列表）；越界/无颜色模式返回 #null。
//    图形层此前只有写入通路，Scheme App 看不到屏幕上已画好的像素；有了读回，
//    "先把底图画上去、再把像素读回来自行处理"（例如自建 mip 链）就不必再把底图
//    像素额外做成数据文件随 App 发布。读取**不受裁剪矩形**影响。
int32_t am_native_Gfx_get_pixel(am_runtime_t *rt, am_process_t *proc);

// (Gfx.read_row y:Number) : List | #null
// —— 读第 y 行整行，返回长度 width*3 的扁平列表 (r g b r g b …)（0..255）；越界返回 #null。
//    一次取一行（而非逐像素）是为了让"把整屏读回 Scheme"只花一次 native 调用/行。
int32_t am_native_Gfx_read_row(am_runtime_t *rt, am_process_t *proc);

// (Gfx.image_size path:String) : List | #null
// —— 图片原始尺寸 (宽 高)。只读文件头（stbi_info），不解码像素，
//    供**排版阶段**算等比缩放与行高；文件缺失/格式不支持返回 #null。
int32_t am_native_Gfx_image_size(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_image path:String x:Number y:Number w:Number h:Number) : Boolean
// —— 从文件读图、缩放到 (w,h) 并绘制（宿主侧带 LRU 缓存；像素永不进解释器堆）。
//    路径规则与 (native Fs) 完全一致（相对业务资源根、拒绝 ".."）。
//    失败（文件缺失/解码失败/尺寸非法）返回 #f —— 供调用方画占位框兜底。
//    注：这条路径按 **RGB 直写**（丢弃 alpha），用于照片/插图；透明背景的图标/精灵
//    请用下面的 sprite 系列。
int32_t am_native_Gfx_draw_image(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_image_region path:String sx:Number sy:Number sw:Number sh:Number
//                        dx:Number dy:Number dw:Number dh:Number) : Boolean
// —— 从图集文件的源矩形 (sx,sy,sw,sh) 裁剪并缩放到屏幕矩形 (dx,dy,dw,dh)。
//    整张图集解码一次常驻宿主侧缓存（按路径 LRU，与 draw_image 的缩放结果缓存独立）；
//    RGB 直写语义同 draw_image（忽略 alpha，适合不透明图块/预叠底色的精灵）。
//    源矩形越界/目标越界自动裁剪；失败（路径非法/文件缺失/解码失败/尺寸非法）返回 #f。
int32_t am_native_Gfx_draw_image_region(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_image_refract path:String x:Number y:Number w:Number h:Number
//                         grid_w:Number grid_h:Number height:List strength:Number) : Boolean
// —— **高度场折射**（水波/水面波纹）：图像缩放到 (w,h) 后，按 grid_w×grid_h 的
//    **高度场**（水位/振幅栅格，行优先；0 = 平静水面，全零即原样输出）对每个像素做
//    折射位移采样：
//        src = dst − strength · ∇h      （∇h 为逐格中心差分，双线性插值到像素）
//    偏移由水面**法向**（高度场梯度）决定：圆形外扩的波纹，梯度天然沿半径方向，
//    因此折射纹样**圆形对称于波源**，与波源在屏幕何处无关。**不要**改用"以矩形中心
//    为原点的径向缩放"（ui_ripple.c 的写法）——那会把位移锚在画面中心上，波纹再圆
//    也会被拉成非对称形变。
//    栅格不必与目标尺寸成整数倍关系：位移按**格中心双线性插值**放大到像素（粗栅格
//    不露块状边界），纹理采样也是双线性过滤。纹理经图像缓存（键 = 路径 + 目标尺寸），
//    像素不进解释器堆；strength 为单位坡度的像素位移量（量纲：像素 / 高度单位）。
//    失败（列表长度不足 / 参数非法 / 读文件或解码失败）返回 #f。
//    Scheme 侧示例（绘制 320x240 底图，波场 80x60）：
//        (Gfx.draw_image_refract "wallpaper/wp.png" 0 0 320 240 80 60 amp 0.02)
int32_t am_native_Gfx_draw_image_refract(am_runtime_t *rt, am_process_t *proc);

// (Gfx.sprite_info path:String) : List | #null
// —— 透明背景贴图的原始尺寸 (宽 高)。解码一次即常驻宿主侧 RGBA 缓存（预热作用），
//    失败返回 #null。
int32_t am_native_Gfx_sprite_info(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_sprite path:String cx:Number cy:Number) : Boolean
// —— 按**原始尺寸**、以 (cx,cy) 为**中心**做 alpha 混合绘制（透明背景 PNG 专用；
//    LRU 缓存按路径键，像素不进解释器堆）。失败返回 #f。
int32_t am_native_Gfx_draw_sprite(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_sprite_rotated path:String px:Number py:Number angle:Number) : Boolean
// —— 同上，但以 (px,py) 为枢轴（贴图**上缘横向中点**）旋转 angle 弧度后绘制。
//    几何与 C 版 ui_icon_draw_rotated 一致（黄金矿工的钩爪随绳角转动）。
int32_t am_native_Gfx_draw_sprite_rotated(am_runtime_t *rt, am_process_t *proc);

// (Gfx.rounded_rect x y w h r_tl r_tr r_br r_bl r g b mode) : #undefined
// —— 圆角矩形（= C 版 gfx_draw_rounded_rectangle）。mode>=4 时按 alpha 混合
//   （水池 App 的控件栏底板用 mode=110 的半透明黑）。
int32_t am_native_Gfx_rounded_rect(am_runtime_t *rt, am_process_t *proc);

// (Gfx.draw_text_centered font text cx cy r g b mode) : #undefined
// —— 以 (cx,cy) 为行框中心绘制一行文本（= C 版 gfx_font_draw_text_centered）。
int32_t am_native_Gfx_draw_text_centered(am_runtime_t *rt, am_process_t *proc);

// (Gfx.refresh) : #undefined —— 推帧上屏（脏区局部刷新）
int32_t am_native_Gfx_refresh(am_runtime_t *rt, am_process_t *proc);

// (Gfx.scroll_up rows:Number) : #undefined
// —— 把整个帧缓冲向上滚动 rows 行（= C 版 gfx_scroll_up；滚动后整屏标脏），
//    底部 rows 行的内容保留、由调用方覆写。这是「瀑布图」类显示的基本设施：
//    声谱图（app/spectrogram.scm）每来一列就上滚 ROW_H 行、只在底部画新列，
//    历史画面自然保留。若反过来「每帧整屏重画历史」，Scheme 侧就得把上百行 ×
//    数百列的强度值留在解释器堆里，代价高一个量级（每列 294 个堆对象）。
//    rows ≤ 0 或 ≥ 画布高度时为空操作（与 C 版一致）。
int32_t am_native_Gfx_scroll_up(am_runtime_t *rt, am_process_t *proc);


#ifdef __cplusplus
}
#endif

#endif
