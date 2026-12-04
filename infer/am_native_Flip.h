////////////////////////////////////////////////////////////////////////////
//  Native Library : Flip —— FLIP 流体求解器（flip.c）的灵机（Animac）中介层
//
//  为什么需要本库：
//    「沙漏番茄钟」（C 版 infer/ui_flip.c + infer/flip.c）的界面在 2026-12 用 Scheme
//    重做成了灵机 App（app/hourglass.scm）。分层与 C 版一致：
//        flip.c        FLIP 求解 + 粒子/网格渲染（纯计算与像素写入，不含 UI 概念）
//        am_native_Flip.c  本文件：把 flip.c 的公开接口包成本地库
//        app/hourglass.scm UI 层（版面/配色/控件/计时/报警状态机，全在 Scheme）
//
//  边界为什么划在这里：
//    · 求解器是**逐粒子 × 逐格点的内层循环**（637 颗粒子、33×25 MAC 网格、每帧
//      Jacobi 压力迭代 + 粒子分离），Scheme 侧做不到 30fps（这正是 C 版把物理放进
//      flip.c 的原因）；界面则是几十个图元 + 状态机，Scheme 侧毫无压力，而且重做版面
//      不必重编固件（灵机 App 的既定好处）。
//    · 渲染（粒子点阵 / 密度网格）留在 flip.c：它是求解器的**可视化**，与求解共用同一
//      份状态（粒子颜色年龄、网格 cell_color），搬出来只会多一次拷贝。UI 层只负责
//      「流体画在屏幕哪一块」（视口矩形由本库的 step 逐帧传入），以及画在流体**之上**
//      的沙漏实体/玻璃/控件。
//
//  栈纪律（上游本地库契约 N1/N2/N6，见 doc/todo/stack_bal.md §11）：
//    值型函数（upper/lower/theme）压 1 个值；语句型函数（init/step/color/vibrate/
//    cleanup）压 1 个 #undefined。任何函数都不得压 0 个或 2 个以上值。
//    为什么 upper/lower 不做成「step 返回一个两元素列表」：step 每帧都调，每帧分配
//    一个列表就是每帧一份垃圾（30fps × 几十秒的番茄钟里非常可观）；改成两个只读
//    访问器后 step 零分配。
//
//  Scheme 侧用法（app/hourglass.scm）：
//      (native Flip)
//      (Flip.init 1.333333 1.0 24 (System.timestamp) 1)      ; 沙漏模式
//      (Flip.step gx gy 0.0266 0.8 20 2 1.0 1 1 1 0 throttle vx vy vw vh)
//      (define up (Flip.upper))
//      (Flip.color 0)                                        ; 黄（暖沙）
//
//  坐标与重力约定（与 flip.c / ui_flip.c 逐字一致）：
//    · 世界坐标 y **向上**为正（视口内 py = 视口底 − y·scale），所以「重力朝屏幕下方」
//      是 gravity_y < 0（缺省 -9.8）。注意这与 (native Imu) 的屏幕系（y 向下）
//      **y 分量符号相反**——App 侧要取反后再传进来（见 app/hourglass.scm 的说明）。
//    · pool_width/pool_height 是**世界尺寸**（C 版传屏宽高比 k 与 1.0），resolution 是
//      纵向网格数（C 版 FLIP_RESOLUTION = 24）。三者决定网格分辨率与粒子数；视口像素
//      尺寸只影响渲染缩放，不影响物理。
////////////////////////////////////////////////////////////////////////////

#ifndef __AM_NATIVE_FLIP_H__
#define __AM_NATIVE_FLIP_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "animac.h"

// 由 infer/am_native_Flip.c 定义
extern const am_native_lib_entry_t am_native_Flip_lib;

// (Flip.init pool_width:Number pool_height:Number resolution:Number
//            seed:Number hourglass_enabled:Number) : #undefined
//   —— 重建流体（内部先 flip_cleanup 再 flip_init，可反复调用：复位/切换模式都用它）。
//   hourglass_enabled 非 0 = 沙漏固体边界（粒子初始在上腔），0 = 矩形槽（粒子沉降在
//   槽底）。seed 影响瓶颈节流的伪随机释放序列（C 版传宿主时间戳）。
int32_t am_native_Flip_init(am_runtime_t *rt, am_process_t *proc);

// (Flip.step gravity_x:Number gravity_y:Number dt:Number flip_ratio:Number
//            pressure_iters:Number particle_iters:Number over_relaxation:Number
//            compensate_drift:Number separate_particles:Number
//            show_particles:Number show_grid:Number throttle:Number
//            vx:Number vy:Number vw:Number vh:Number) : #undefined
//   —— 推进一帧并把粒子/网格画进**当前绑定的 Gfx 目标**的视口矩形 (vx,vy,vw,vh)。
//   throttle 是瓶颈节流程度（0 完全不节流 … 100 彻底堵住），只有沙漏模式有意义。
int32_t am_native_Flip_step(am_runtime_t *rt, am_process_t *proc);

// (Flip.upper) : Number —— 上一次 step 之后位于沙漏/槽**上半**（世界 y ≥ 中线）的粒子数
int32_t am_native_Flip_upper(am_runtime_t *rt, am_process_t *proc);

// (Flip.lower) : Number —— 同上，下半的粒子数
int32_t am_native_Flip_lower(am_runtime_t *rt, am_process_t *proc);

// (Flip.color style:Number) : #undefined —— 配色风格（纯渲染）：
//   0 黄（暖沙，默认） 1 蓝 2 绿 3 青 4 原彩色（蓝粒子 + 彩虹密度网格）。越界按 0。
int32_t am_native_Flip_color(am_runtime_t *rt, am_process_t *proc);

// (Flip.vibrate level:Number) : #undefined —— 振动马达（0=停，1~255=强度）。
//   沙漏流完后的「鸣震 600ms / 静默 600ms」报警由 App 的跨帧状态机驱动，本函数只是
//   HAL 出口（= C 版 ui_flip.c 的 set_vibration）。无马达平台（Linux/WASM）为空操作。
int32_t am_native_Flip_vibrate(am_runtime_t *rt, am_process_t *proc);

// (Flip.theme) : Number —— 宿主全局主题：0=深色 1=浅色（对齐 ui_color_style）。
//   C 版 ui_flip.c 按主题切换 chrome 配色；Scheme App 拿不到 Global_State，故由宿主
//   每帧经 am_native_flip_set_theme 写进来。
int32_t am_native_Flip_theme(am_runtime_t *rt, am_process_t *proc);

// (Flip.cleanup) : #undefined —— 释放求解器内存（App 收尾时调用；宿主销毁解释器时
//   不调也不会泄漏——flip.c 的缓冲是进程级 malloc，退出进程即回收）。幂等。
int32_t am_native_Flip_cleanup(am_runtime_t *rt, am_process_t *proc);

// ---------------------------------------------------------------------------
// 宿主服务接口（Scheme 侧不可见）
// ---------------------------------------------------------------------------

// 写入当前主题（0=深色 1=浅色）。宿主（ui_scheme_app.c / 回归台）每帧调用一次，
// 与 am_native_gfx_bind 同一分工：宿主全局状态由宿主告诉本地库。
void am_native_flip_set_theme(int32_t is_light);

#ifdef __cplusplus
}
#endif

#endif
