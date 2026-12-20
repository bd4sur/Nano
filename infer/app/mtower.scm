;@id=mtower
;@title=魔塔
;@version=2026-12-15
;; ============================================================================
;; 魔塔 v1.12 —— 灵机应用程序（Scheme App，WASM GUI 目标为主，全平台通用）
;;
;; 参照实现：https://github.com/gdut-yy/MagicTower （Java/Swing 仿制版 魔塔 v1.12）
;;   · 素材（贴图/玩家精灵/应用图标）与 27 层关卡数据都由 tools/gen_mtower_assets.py
;;     从该仓库离线导出（见该脚本头部的说明），产物已入库：
;;        app/mt/tiles.png                         20x20 图块图集（两帧，200x400）
;;        app/mt/player.png                        玩家四向精灵图集（4 格横排 RGBA）
;;        （关卡数据与图集映射已内联在本文件下方的生成区）
;;     导出后运行期不再依赖上游仓库。
;;   · 规则逐条对照上游 MTGame.interaction / BattleUtil / ForecastUtil / ShopUtil /
;;     MapData（每层 11x11、初始属性、上下楼落点、怪物 33 种属性、商店选项与价格）。
;;
;; 图块 id 语义（= 上游同一张图的名字）：
;;    0 地面      1 墙        2 黄门      3 蓝门      4 红门      5 石柱
;;    6 黄钥匙    7 蓝钥匙    8 红钥匙    9 蓝宝石(+3防)  10 红宝石(+3攻)
;;   11 小血瓶(+200生命)     12 大血瓶(+500生命)
;;   13 上楼     14 下楼     15 护栏(不可过)  19 火海  20 星空  21/23 装饰墙
;;   22 商店     24 仙子     25 小偷     26 神秘老人  27 商人  28 公主
;;   30 小飞羽(升1级) 31 大飞羽(升3级) 32 幸运十字架 33 圣水瓶(生命x2)
;;   34 圣光徽(L 预测) 35 风之罗盘(J 跳跃) 36 钥匙盒 38 星光神榔 39 金块(+300金)
;;   40..70 怪物（属性见下方 MONS）  71 铁剑(+10攻) 73 钢剑(+30攻) 75 圣光剑(+120攻)
;;   76 铁盾(+10防) 78 钢盾(+30防) 80 星光盾(+120防)
;;   115 可过的栅栏  119/129 地面(别名)  181..199 龙/血影壁画（装饰，不可过）
;;   202/203 炎之灵杖/心之灵杖  188 血影(怪物) 198 魔龙(怪物)
;;   301 22层→24层  302 22层→25层  303 24层→22层  304 25层→22层  305 24层→26层
;;
;; 界面（**任意逻辑分辨率 / 任意字号**自适应；下面是 320x240 + 中号 12px 的设计基准）：
;;   ┌───────────────────────┬──────────┐
;;   │ 地图 11x11（20px/格）  │ 状态面板  │  ← 220x220 地图 + 100px 面板
;;   │ 220x220                │ 100x240  │
;;   ├───────────────────────┤          │
;;   │ 消息条 + 计时 220x20   │          │
;;   └───────────────────────┴──────────┘
;;   右上角是统一的「退出」按钮（app/lib/exit.scm），面板里还有 预测/跳跃/帮助/保存 四个按钮。
;;   实际版面由 (layout_init) 按「画布尺寸 + 宿主语义字号」现算（详见下面「布局与常量」的
;;   口径说明）：面板宽 = max(100·K, 内容实测)，格边长 = min(左栏宽, 可用高)/11，
;;   消息条高 = max(20·K, 行高 + 4·K)；多出的竖向空间分给地图居中留白与面板中缝。
;;
;; 操作：
;;   · 方向键 / WASD / 触屏滑动：走一步（滑动是连续的，每滑过 0.7 格走一步）
;;   · 点**相邻**格子：立即与它交互（拾取/开门/打怪/对话）或走上去
;;   · 点**远处**格子：自动寻路走过去（BFS，路线上画亮点 + 终点方框），每 100ms 一格；
;;     **自动行走只走"踩上去什么都不发生"的格子**（地面/可过栅栏），一遇到门/钥匙/道具/
;;     怪物/NPC/商店/楼梯就停在那之前——交互必须由玩家自己再点一下（避免误触发）。
;;     点了这些不可走的格子时，路线指向它**最近的可达邻格**；手动输入（方向键/按下屏幕）、
;;     换层、弹模态框、某格走不动都会立刻作废整条路线。
;;   · 点面板按钮：预测 / 跳跃 / 帮助 / 保存 / 特殊
;;   · 空格 / 回车 / 点画面：推进对话、确认菜单（↑↓ 或点行选择）
;;   · J 跳跃（需风之罗盘）、L 预测（需圣光徽）
;;   · 面板「保存」把当前进度写成 data/mtower/save-YYYYMMDD-HHMM.mt；启动时若发现存档，
;;     先弹「继续游戏（选择存档）/ 新游戏」——继续则用 app/lib/filepicker.scm 挑存档载入
;;
;; 与上游的差异（都是有意的取舍，规则不变）：
;;   · 战斗不弹独立窗口、不逐回合等待玩家：胜负与损失对**必胜**局面是确定的
;;     （上游只在"预测损失 < 当前生命"时才允许开战），故本作把回合演算压缩成
;;     约 6 拍的 HP 竞速动画，结束即结算金币/经验，体感与观感保留、等待变短。
;;   · 上游未接线的两个商店（神秘老人/商人：Tile 26/27）按 ShopUtil 里已经写好的
;;     选项接上（5 楼老人 100 经验升级、5 楼商人卖钥匙、12 楼商人收钥匙、13 楼老人
;;     270 经验升三级；15 楼老人用 500 经验换圣光剑、15 楼商人用 500 金币换星光盾）。
;;   · 剧情文本按小屏重排并精简（仙子两段、公主结局、多层提示），信息点不变。
;;   · **新增寻路自动行走**（上游没有）：触屏上没有方向键时逐格点很累，故加"点远处格自动走"，
;;     并把"自动行走绝不代替玩家做交互"作为硬约束（见上）。
;;   · **剧情补完**：上游只留下对话文本，没接动作。本作补上完整主线——
;;     星光神榔 → 第4层小偷杰克修通第18层隐藏地面 → 两把红钥匙见公主
;;     → 第21层冥灵魔王 → 回第18层通关；第2层老人/商人分别答谢钢剑/钢盾。
;;     剧情状态只编码在图块差异里，旧存档无需迁移。
;;   · 死亡在本作里实际不会发生（开战前就挡住必败/同归于尽的局面），仍保留兜底弹窗。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、没有一元取负、无 let/list/
;; map/append、cond 每子句单个表达式、/ 与 mod 恒返回浮点、块内不 define（改在
;; lambda 体首部 define，靠提升语义）、运行期不每拍造字符串（只有状态变化才重建）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native Table)
(native App)   ; (App.modal_closed) 丢弃在途手势
(native Time)  ; 存档文件名用 UTC 日数/日内秒（32 位宿主上 System.timestamp 会截断）
(native Fs)    ; 存档读写（Fs.read/write/list/mkdir）

(import EX "app/lib/exit.scm")
(import FSX "app/lib/fsx.scm")          ; join / ext_of（与文件管理器/选择器同一套路径规则）
(import FP "app/lib/filepicker.scm")    ; 载入存档用的文件选择器（状态机 + 每拍 step）

;; ============================================================================
;; 图集元数据与关卡数据（由 tools/gen_mtower_assets.py 生成的区块，请勿手工编辑）
;; ============================================================================

;; >>> MT_GENERATED_TILES >>>
; 由 tools/gen_mtower_assets.py 从 MagicTower 素材生成，请勿手工编辑。
; 图块图集：frame 0 在上半区、frame 1 在下半区；每格 TILE x TILE。
(define SHEET "app/mt/tiles.png")
(define SHEET_COLS 10)
(define SHEET_ROWS 10)
(define SHEET_FRAMES 2)
(define SHEET_PX 20)

;; 图块 id -> 槽位号（槽位 -> 图集列/行）
(define CELLS
  '(
    (0 0) (1 1) (2 2) (3 3) (4 4) (5 5) (6 6) (7 7)
    (8 8) (9 9) (10 10) (11 11) (12 12) (13 13) (14 14) (15 15)
    (19 16) (20 17) (21 18) (22 19) (23 20) (24 21) (25 22) (26 23)
    (27 24) (28 25) (30 26) (31 27) (32 28) (33 29) (34 30) (35 31)
    (36 32) (38 33) (39 34) (40 35) (41 36) (42 37) (43 38) (44 39)
    (45 40) (46 41) (47 42) (48 43) (49 44) (50 45) (51 46) (52 47)
    (53 48) (54 49) (55 50) (56 51) (57 52) (58 53) (59 54) (60 55)
    (61 56) (62 57) (63 58) (64 59) (65 60) (66 61) (67 62) (68 63)
    (69 64) (70 65) (71 66) (73 67) (75 68) (76 69) (78 70) (80 71)
    (115 72) (119 73) (129 74) (181 75) (182 76) (183 77) (184 78) (185 79)
    (186 80) (187 81) (188 82) (189 83) (191 84) (192 85) (193 86) (194 87)
    (195 88) (196 89) (197 90) (198 91) (199 92) (202 93) (203 94) (301 95)
    (302 96) (303 97) (304 98) (305 99)
  ))

;; 玩家四向精灵图集（横排 4 格，每格 SHEET_PX x SHEET_PX）
(define PLAYER_SHEET "app/mt/player.png")
(define PLAYER_PX 20)
(define PLAYER_COUNT 4)
;; <<< MT_GENERATED_TILES <<<

;; >>> MT_GENERATED_MAPS >>>
; 由 tools/gen_mtower_assets.py 从 MagicTower（gdut-yy/MagicTower）的 MapData.java 生成，请勿手工编辑。
; 每层 11x11 格、行优先展平为 121 个数字；楼层顺序与上游 LvMap 相同（0..25 为各层，26 为地下层）。
; 图块 id 的语义见 app/mtower.scm 文件头的对照表。

;; 各层图块（每层 121 个）
(define MAPS
  '(
    ; 第 0 层
    (1 20 20 20 20 13 20 20 20 20 1 1 20 20 20 20 0 20 20 20
     20 1 1 20 20 20 20 0 20 20 20 20 1 1 20 20 20 20 0 20
     20 20 20 1 1 20 20 20 20 0 20 20 20 20 1 1 20 20 20 20
     0 20 20 20 20 1 1 1 20 20 20 0 20 20 20 1 1 1 1 1
     1 1 2 1 1 1 1 1 19 1 19 1 0 24 0 1 19 1 19 19
     19 19 19 19 0 19 19 19 19 19 19 19 19 19 19 0 19 19 19 19
     19)
    ; 第 1 层
    (13 0 6 40 41 40 0 0 0 0 0 1 1 1 1 1 1 1 1 1
     1 0 11 0 44 2 0 1 11 6 11 1 0 6 44 10 1 0 1 11
     6 11 1 0 1 2 1 1 0 1 1 1 43 1 0 6 45 0 1 0
     2 63 40 42 1 0 9 0 7 1 0 1 1 1 1 1 0 1 2 1
     1 0 0 0 0 0 0 0 0 45 0 1 1 4 1 1 1 2 1 11
     12 6 1 8 0 0 1 6 46 7 11 34 6 1 0 14 0 1 6 6
     6)
    ; 第 2 层
    (14 1 0 55 0 1 10 9 6 8 1 0 1 9 1 12 1 10 9 6
     7 1 0 1 6 1 6 1 10 9 6 54 1 0 1 6 1 6 1 1
     1 1 2 1 0 1 0 1 0 0 0 2 0 0 1 0 1 2 1 1
     2 1 1 2 1 1 0 5 0 0 0 0 1 0 54 0 1 0 1 2
     1 1 3 1 115 1 115 1 0 1 6 1 12 11 1 0 1 0 1 0
     1 6 1 12 11 1 0 1 0 1 13 1 10 1 12 11 1 26 1 27
     1)
    ; 第 3 层
    (71 41 6 1 23 22 21 1 1 1 1 41 6 0 1 0 0 0 1 0
     42 0 6 44 0 1 1 2 1 1 0 1 0 1 2 1 1 0 44 0
     1 6 1 41 0 0 0 1 1 1 0 1 6 1 42 40 1 0 42 41
     42 0 1 6 1 41 40 1 1 1 1 1 0 0 0 1 0 0 0 0
     0 0 1 1 2 1 1 0 1 1 1 1 42 1 41 0 41 1 0 1
     0 0 0 0 1 9 42 6 1 0 14 0 1 1 1 1 10 12 6 1
     13)
    ; 第 4 层
    (0 43 0 1 0 25 0 1 0 43 0 2 1 2 1 0 0 0 1 2
     1 2 0 1 0 1 1 115 1 1 0 1 0 0 1 44 1 48 49 48
     1 44 1 0 42 1 11 1 9 48 9 1 11 1 42 42 1 11 1 1
     4 1 1 11 1 42 41 1 0 1 46 47 46 1 0 1 41 0 1 0
     1 10 46 10 1 0 1 0 0 1 0 1 1 3 1 1 0 1 0 0
     1 0 1 6 0 6 1 0 1 0 13 1 0 43 0 0 0 43 0 1
     14)
    ; 第 5 层
    (36 1 11 1 12 63 0 0 63 6 7 0 1 10 1 63 0 0 0 0
     63 6 48 1 0 1 45 0 1 1 2 1 1 0 2 63 1 76 45 1
     0 46 45 27 48 1 0 1 1 1 1 0 0 0 45 10 1 0 0 0
     42 44 0 0 0 0 9 1 1 43 1 1 1 1 0 0 0 0 26 1
     43 1 0 0 0 46 47 0 1 1 1 42 1 2 1 3 1 2 1 0
     0 1 0 1 42 1 9 2 0 1 14 0 42 0 0 0 1 6 1 13
     1)
    ; 第 6 层
    (30 56 1 9 1 6 51 39 1 12 12 56 6 1 10 1 0 6 51 1
     65 12 6 49 3 0 3 49 0 6 1 0 65 0 0 1 47 1 0 0
     0 1 52 0 1 1 1 4 1 1 1 1 1 2 1 0 0 64 0 6
     6 6 0 64 0 0 0 1 1 1 1 1 1 1 1 1 1 0 1 48
     2 48 0 0 0 0 0 1 0 1 2 1 2 1 1 1 1 3 1 0
     1 48 1 0 0 1 1 0 0 1 0 0 0 1 13 0 2 2 0 14
     1)
    ; 第 7 层
    (13 0 0 0 0 0 0 0 1 1 1 1 1 0 49 1 3 1 56 0
     1 1 1 0 49 9 1 50 1 10 56 0 1 0 0 1 1 1 15 1
     1 1 0 0 0 0 3 50 115 32 15 50 3 0 0 0 1 1 1 1
     15 1 1 1 1 0 0 1 11 10 1 50 1 9 11 1 0 0 1 6
     11 1 3 1 11 6 1 0 0 1 1 7 7 12 7 7 1 1 0 0
     0 1 1 1 4 1 1 1 0 0 1 0 0 2 14 0 0 2 0 0
     1)
    ; 第 8 层
    (14 1 0 0 0 0 1 0 6 56 0 0 1 0 1 1 2 1 2 1
     1 0 0 1 0 1 0 0 3 0 0 1 10 0 1 0 1 60 1 1
     1 48 1 43 48 1 0 1 11 1 13 0 0 1 43 49 1 9 1 11
     1 1 1 1 1 0 48 1 43 1 0 0 0 1 0 49 0 0 1 43
     1 1 1 47 1 2 1 1 0 1 0 56 0 1 56 1 0 0 0 0
     1 1 1 2 1 0 1 1 1 0 0 0 60 0 0 1 0 51 50 51
     0)
    ; 第 9 层
    (35 6 0 1 1 1 0 0 0 1 0 6 0 66 2 0 0 0 1 0
     2 56 1 2 1 1 0 1 1 1 0 1 6 0 0 0 1 0 1 0
     0 0 1 6 0 0 0 4 0 1 14 1 0 1 11 1 3 1 1 0
     1 1 1 0 1 1 9 52 10 1 60 1 13 1 0 1 11 1 2 1
     1 0 0 0 2 0 1 6 56 11 56 1 1 3 1 1 0 1 6 7
     56 11 1 65 60 65 1 0 2 56 73 7 56 2 12 65 12 1 0 1
     0)
    ; 第 10 层
    (0 1 1 9 66 1 66 10 1 1 0 0 0 1 1 2 1 2 1 1
     0 52 0 0 0 0 0 1 0 0 0 52 12 0 1 0 1 1 1 1
     1 0 1 1 48 1 0 0 6 6 6 0 0 1 6 49 1 0 1 1
     1 1 2 1 1 6 48 1 0 115 0 14 1 0 2 49 0 0 1 1
     1 1 1 1 2 1 1 0 0 1 11 9 10 1 0 49 0 1 6 0
     1 11 9 10 4 60 1 60 1 6 13 1 11 9 10 1 7 1 7 1
     11)
    ; 第 11 层
    (11 1 6 1 7 1 8 1 12 78 12 11 1 6 1 7 1 8 1 68
     69 68 11 1 6 1 7 1 8 1 0 68 0 2 1 2 1 2 1 2
     1 1 3 1 0 0 0 0 0 1 0 0 0 0 0 2 1 1 3 1
     1 1 3 1 1 2 9 1 0 68 12 67 12 68 0 1 10 9 1 66
     1 1 1 1 1 66 1 10 9 1 66 1 23 22 21 1 66 1 10 1
     1 4 1 11 0 11 1 4 1 1 14 0 0 0 0 0 0 0 0 0
     13)
    ; 第 12 层
    (27 9 1 0 54 55 54 0 1 12 38 10 0 1 0 1 2 1 0 1
     0 12 0 0 1 0 1 55 1 0 1 0 0 0 67 1 0 1 6 1
     0 1 58 0 67 61 1 0 1 6 1 0 1 57 58 1 3 1 0 1
     11 1 0 1 3 1 0 0 0 0 1 11 1 0 0 0 0 1 1 1
     0 1 1 1 0 1 1 1 9 67 2 68 68 69 68 68 2 67 10 1
     1 1 1 1 3 1 1 1 1 1 13 0 0 0 0 0 0 0 0 0
     14)
    ; 第 13 层
    (0 67 0 0 0 0 0 1 0 61 0 0 1 1 1 1 1 2 1 0
     1 0 0 1 0 0 68 0 0 1 0 1 0 12 1 4 1 1 1 0
     1 0 1 0 54 1 0 0 61 1 68 1 10 1 0 55 1 0 62 15
     1 69 1 10 1 0 54 1 61 115 26 1 68 1 10 1 9 0 1 1
     1 1 1 0 1 0 1 9 0 54 0 1 0 0 0 61 0 1 9 1
     1 0 1 12 1 1 1 1 1 0 14 0 0 3 0 13 1 31 62 2
     0)
    ; 第 14 层
    (1 0 58 36 13 0 0 0 0 0 1 1 0 12 1 1 1 1 1 12
     0 1 1 0 1 1 1 1 1 1 1 0 1 1 0 1 1 1 33 1
     1 1 0 1 1 0 1 1 1 115 1 1 1 0 1 1 0 11 1 1
     61 1 1 11 0 1 1 0 20 20 1 62 1 20 20 0 1 1 0 20
     20 1 61 1 20 20 0 1 1 0 20 20 1 3 1 20 20 0 1 1
     68 69 68 3 0 3 68 69 68 1 1 1 1 1 1 14 1 1 1 1
     1)
    ; 第 15 层
    (0 0 0 0 14 20 13 0 0 0 0 0 20 20 20 20 20 20 20 20
     20 0 0 20 20 1 1 1 1 1 20 20 0 0 20 1 1 26 1 27
     1 1 20 0 0 20 1 1 9 1 9 1 1 20 0 0 20 1 1 10
     1 10 1 1 20 0 0 20 20 1 0 1 0 1 20 20 0 0 20 20
     1 2 1 2 1 20 20 0 0 20 20 20 0 0 0 20 20 20 0 0
     20 20 20 20 4 20 20 20 20 0 0 0 0 0 0 0 0 0 0 0
     0)
    ; 第 16 层
    (20 20 20 20 20 0 14 20 20 20 20 20 20 20 20 20 0 20 20 20
     20 20 20 20 20 20 20 0 20 20 20 20 20 20 20 20 20 1 4 1
     20 20 20 20 20 20 20 1 26 119 1 1 20 20 20 20 20 20 1 1
     53 1 1 20 20 20 20 20 20 1 1 0 1 1 20 20 20 20 20 20
     1 1 13 1 1 20 20 20 20 20 20 20 1 1 1 20 20 20 20 20
     20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
     20)
    ; 第 17 层
    (20 58 62 0 0 0 0 0 0 0 58 20 62 20 20 20 20 20 20 20
     20 0 20 0 20 58 0 0 0 0 0 0 58 20 0 20 0 20 20 20
     20 20 20 20 20 0 20 0 20 58 0 0 0 58 20 20 0 20 58 0
     0 20 20 20 0 20 20 0 20 20 20 20 20 58 0 58 20 20 62 20
     20 20 14 20 0 20 20 20 20 58 62 0 70 0 20 58 0 0 58 20
     20 20 20 20 20 20 20 20 20 0 13 0 70 0 0 0 0 0 0 0
     58)
    ; 第 18 层
    (20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
     20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 1 1 1
     20 20 20 20 20 20 20 1 1 28 1 1 20 20 20 20 20 20 1 1
     115 1 1 20 20 20 20 20 20 1 1 4 1 1 20 20 20 20 20 20
     20 1 4 1 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
     20 20 20 20 20 20 20 20 20 20 14 0 0 0 0 0 0 0 0 0
     13)
    ; 第 19 层
    (0 0 0 0 0 0 0 0 0 0 0 0 20 0 20 20 20 20 20 0
     20 0 0 20 0 20 20 20 20 20 0 20 0 0 20 0 20 20 13 20
     20 0 20 0 0 20 0 20 20 0 20 20 0 20 0 0 20 53 20 20
     0 20 20 53 20 0 0 20 115 20 20 59 20 20 115 20 0 0 20 75
     20 20 129 20 20 80 20 0 0 20 20 20 20 0 20 20 20 20 0 0
     20 20 20 20 0 20 20 20 20 0 0 0 0 0 0 0 0 0 0 0
     14)
    ; 第 20 层
    (70 10 50 11 62 8 62 11 50 10 70 12 20 6 20 7 20 7 20 6
     20 12 20 9 50 0 58 0 58 0 50 9 20 11 20 6 20 0 14 0
     20 6 20 11 62 7 58 0 0 0 0 0 58 7 62 8 20 0 20 0
     20 0 20 0 20 8 62 7 58 0 0 0 0 0 58 7 62 11 20 6
     20 0 13 0 20 6 20 11 20 9 50 0 58 0 58 0 50 9 20 12
     20 6 20 7 20 7 20 6 20 12 70 10 50 11 62 8 62 11 50 10
     70)
    ; 第 21 层
    (20 20 20 20 20 20 20 20 20 20 20 20 20 0 0 20 13 20 0 0
     20 20 20 0 0 20 20 57 20 20 0 0 20 20 0 0 0 20 57 20
     0 0 0 20 20 20 0 0 0 0 0 0 0 20 20 20 20 0 0 0
     0 0 0 0 20 20 20 20 20 0 0 20 0 0 20 20 20 20 20 20
     20 15 14 15 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
     20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
     20)
    ; 第 22 层
    (20 20 20 20 20 14 20 20 20 20 20 20 20 20 20 20 0 20 20 20
     20 20 20 20 20 20 0 0 24 20 20 20 20 15 15 15 20 20 4 20
     20 15 15 15 10 10 15 20 20 39 20 20 15 9 9 13 10 58 4 39
     0 39 4 58 9 302 10 10 15 20 20 39 20 20 15 9 9 15 15 15
     20 20 4 20 20 15 15 15 20 20 20 15 15 58 15 15 20 20 20 20
     20 20 15 12 12 12 15 20 20 20 20 20 20 15 12 301 12 15 20 20
     20)
    ; 第 23 层
    (58 0 0 10 10 10 0 0 20 0 12 0 20 20 20 20 20 20 0 3
     0 20 10 20 20 57 58 58 58 0 20 0 20 10 20 20 30 20 20 20
     20 20 0 20 0 57 20 20 20 20 20 20 39 0 20 20 4 59 115 202
     20 20 39 3 0 14 0 57 20 20 20 20 20 20 39 0 20 10 20 20
     30 20 20 20 20 20 0 20 10 20 20 57 58 58 58 0 20 0 20 0
     20 20 20 20 20 20 0 3 0 20 58 0 0 10 10 10 0 0 20 0
     12)
    ; 第 24 层
    (12 20 20 20 20 303 20 20 20 20 12 0 0 0 0 0 0 0 0 0
     0 0 20 3 20 20 36 3 36 20 20 3 20 0 0 0 20 20 36 20
     20 0 0 0 0 20 58 20 20 20 20 20 58 20 0 0 20 58 20 20
     20 20 20 58 20 0 11 20 58 20 20 305 20 20 58 20 11 11 20 57
     31 20 115 20 31 57 20 11 11 20 20 20 20 59 20 20 20 20 11 0
     20 20 20 57 4 57 20 20 20 0 58 0 12 12 0 20 0 12 12 0
     58)
    ; 第 25 层
    (12 0 20 0 0 0 9 9 9 0 58 20 0 3 0 20 20 20 20 20
     20 0 20 0 20 0 58 58 58 57 20 20 9 20 0 20 20 20 20 20
     30 20 20 9 20 0 39 20 20 20 20 20 20 57 0 304 0 3 39 20
     20 203 115 59 4 20 20 0 39 20 20 20 20 20 20 57 0 20 0 20
     20 20 20 20 30 20 20 9 20 0 20 0 58 58 58 57 20 20 9 20
     0 3 0 20 20 20 20 20 20 0 12 0 20 0 0 0 9 9 9 0
     58)
    ; 第 26 层
    (19 19 19 15 15 15 15 15 19 19 19 19 19 19 15 191 192 193 15 19
     19 19 19 19 19 15 194 195 196 15 19 19 19 19 19 19 15 197 198 199
     15 19 19 19 19 19 19 15 15 0 15 15 19 19 19 19 12 12 12 12
     57 12 12 12 12 19 19 19 19 19 19 58 19 19 19 19 19 19 19 19
     30 58 59 58 30 19 19 19 19 19 19 19 19 58 19 19 19 19 19 19
     19 19 19 12 57 12 19 19 19 19 19 19 19 19 19 0 19 19 19 19
     19)
  ))

;; 上楼落点（进入第 N 层时玩家站在 initPos[N]）
(define INITPOS '((5 9) (5 9) (0 1) (1 10) (10 9) (1 10) (9 9) (5 10) (0 1) (6 3) (4 6) (1 10) (9 10) (1 10) (5 9) (3 0) (5 0) (5 8) (1 10) (9 10) (5 4) (5 5) (5 1) (9 5)))

;; 下楼落点（回到第 N 层时玩家站在 finPos[N]）
(define FINPOS '((5 1) (1 0) (0 9) (10 9) (0 9) (9 9) (5 10) (1 0) (7 4) (6 7) (0 9) (9 10) (1 10) (4 10) (5 0) (7 0) (5 7) (1 10) (9 10) (5 4) (5 8) (5 2) (1 5) ()))

(define N_FLOORS 27)
;; <<< MT_GENERATED_MAPS <<<

;; ============================================================================
;; 布局与常量
;; ============================================================================

;; 版面：设计基准 = 320×240 + 中号 12px 字模。下面这些量都写成**设计 px**，
;; 运行时由 (layout_init) 现算成屏幕 px（初值 = 320×240 + 12px 下的现值，任何异常
;; 情形都还有一份可用版面）。比例口径与 app/gomoku.scm / app/nanochat.scm 同一套：
;;   · 厚度量（内外边距、间隙、线宽、最小控件高）跟
;;     K = min(max(min(W/320, H/240), 中号px/12), H/240)（下限 0.35），即 u(n) = max(1, round(n·K))；
;;   · 几何主体由「可用空间 ÷ 基准比例」现算，不靠乘 K：
;;       面板宽 = max(100·K, 内容实测所需)（上限 0.60·W）→ 左栏宽 = W − 面板宽
;;       格边长 = floor(min(左栏宽, 屏高 − 消息条高) / 11)   ← 地图恒为正方形
;;       消息条高 = max(20·K, 行高 + 4·K)
;;   · 字号取宿主语义档位「中号」（320×240→12、480×360/480×480→18、640×480→24、960×720→36），
;;     行高/墨迹高/逐字步进全部问宿主；文字一律 (Gfx.draw_text_px) 显式字号绘制，
;;     宽度一律 (Gfx.text_width_px) 实测（不再按「12px 等宽」估宽，也不再依赖 set_font 单例）。
;;   · 界面字号 UF = 中号；若中号比版面装得下的上限还大（320×240 + 24px 之类），逐 px 收小
;;     UF 直到面板与模态框都装得下（下限 8px）——版面绝不越界，只牺牲信息密度。
;;   · 竖向分配：面板属性行 / 钥匙行贴顶，道具槽 + 三行按钮贴底（多出的高度成为中缝）；
;;     地图在左栏内水平 + 竖直居中（480×480 这类高屏多出的 120px 变成上下留白）。
;;   · 右上角「退出」按钮仍由 app/lib/exit.scm 画（它自己按 min(W/320,H/240) 缩放）：
;;     面板首行属性下移到按钮下方、面板标题右缘让开按钮，大字号下也不会互压。
(define DW_BASE 320.0)    ; 设计基准画布宽（比例分母）
(define DH_BASE 240.0)    ; 设计基准画布高
(define SW 320) (define SH 240)   ; 逻辑画布（layout_init 现读宿主）
(define K 1.0)            ; 设计 px → 屏幕 px 的整体比例（厚度量）
(define PM 12)            ; 宿主语义「中号」字号（px）
(define UF 12)            ; 界面字号（= 版面装得下的 PM，可能被收小）
(define ULH 15)           ; UF 行高
(define UINK 11)          ; UF 墨迹高（CJK「中」的基线上高 + 下深）
(define LW 1)             ; 线宽

;; 左栏：地图（11×11 方格）+ 底部消息条
(define GRID 11)          ; 地图边长（格）
(define TILE 20)          ; 每格边长（贴图缩放到这个尺寸绘制）
(define MAPW 220) (define MAPH 220)   ; 地图尺寸（正方形）
(define MX 0) (define MY 0)           ; 地图左上角（左栏内居中）
(define LCOLW 220)        ; 左栏宽（= 屏宽 − 面板宽）
(define STRIPH 20)        ; 消息条高
(define STRIPY 220)       ; 消息条顶（贴屏底）
(define MSGW 150)         ; 消息条里消息的截断宽度（按实测计时宽度现算）

;; 右栏：状态面板
(define PANW 100) (define PANX 220)
(define TITLEY 3)         ; 面板标题墨迹顶
(define STATY 20)         ; 第一行属性墨迹顶
(define ROWSTEP 15)       ; 属性行距
(define KEYY 110)         ; 第一行钥匙墨迹顶
(define KEYSTEP 14)       ; 钥匙行距
(define KICON 12)         ; 钥匙小图标边长
(define SLOTSZ 16)        ; 特殊道具槽边长
(define SLOTY 156)        ; 道具槽顶（贴底锚定在按钮行之上）
(define BTNW 46) (define BTNH 16) (define BTNGAP 4)          ; 两列按钮
(define BTNY0 176) (define BTNY1 196) (define BTNY2 216)     ; 三行按钮顶
(define BTNWF 96)         ; 第三行整行按钮宽

;; 模态框（覆盖地图区域，内部几何全部由 MD* 派生）
(define MDX 2) (define MDY 2) (define MDW 216) (define MDH 216)
(define MDTY 8)           ; 标题墨迹顶
(define MDLX 10) (define MDLY 24) (define MDLW 200)   ; 标题下分隔线
(define MDTX 12) (define MDT0 32)                     ; 正文左缘 / 首行墨迹顶
(define MDWRAP 194)       ; 正文折行宽度
(define MDFOOT 204)       ; 页脚（页码 / 提示）墨迹顶
(define MDPG 11)          ; 文本页一页行数
(define MDRY0 34) (define MDRH 20) (define MDRSTEP 22)   ; 菜单行
(define MDNOTE 170)       ; 菜单页备注行墨迹顶
(define JGX 12) (define JGY 40) (define JGW 29) (define JGH 26) (define JGCOL 7)   ; 跳跃格
(define TOASTWRAP 196)    ; 消息浮条折行宽度
(define BIYX 12) (define BIYY 30) (define BICON 44)      ; 战斗页怪物图标
(define BIX 66) (define BROWH 16)                        ; 战斗页属性块
(define BBARW 196) (define BBARH 10)                     ; 战斗页血量条
(define BLAB1 100) (define BBAR1 116) (define BVAL1 130) ; 战斗页怪物血量
(define BLAB2 146) (define BBAR2 162) (define BVAL2 176) ; 战斗页玩家血量
(define BFOOT 196)                                       ; 战斗页「预测损失」行

(define TICK_MS 33)       ; 主节拍（约 30fps）
(define FAST_TICK_MS 16)  ; 文件选择器活动期间（组件要求 ~60Hz，拖动才跟手）
(define SAVE_DIR "data/mtower")   ; 存档目录（相对业务资源根；Fs.write 会自动建父目录）
(define SAVE_EXT "mt")            ; 存档扩展名（选择器的过滤串）
(define ANIM_MS 500)      ; 图块两帧交替节奏（原版 Swing Timer = 500ms）
(define DRAG_PX 14)       ; 滑动多少像素算走一格（= 0.7 格，layout_init 里按格边长现算）
(define MSG_MS 2600)      ; 长消息浮条停留时间

;; 配色（魔塔的深蓝灰基调）
(define C_PAGE_R 8)   (define C_PAGE_G 10)  (define C_PAGE_B 16)
(define C_PAN_R 18)   (define C_PAN_G 20)   (define C_PAN_B 28)
(define C_LINE_R 58)  (define C_LINE_G 62)  (define C_LINE_B 80)
(define C_LAB_R 130)  (define C_LAB_G 140)  (define C_LAB_B 162)
(define C_VAL_R 232)  (define C_VAL_G 236)  (define C_VAL_B 244)
(define C_GOLD_R 232) (define C_GOLD_G 196) (define C_GOLD_B 120)
(define C_BTN_R 44)   (define C_BTN_G 48)   (define C_BTN_B 62)
(define C_BOFF_R 26)  (define C_BOFF_G 29)  (define C_BOFF_B 38)
(define C_MDL_R 12)   (define C_MDL_G 14)   (define C_MDL_B 22)
(define C_SEL_R 52)   (define C_SEL_G 60)   (define C_SEL_B 82)
(define C_OK_R 140)   (define C_OK_G 212)   (define C_OK_B 150)

;; 图块 id -> 图集槽位表（由下方生成区的 CELLS 建立）
(define TCELL (Table.make))
(define init_tcell
  (lambda ()
    {
      (define i 0)
      (define n (length CELLS))
      (define e '())
      (while (< i n)
        {
          (set! e (get_item CELLS i))
          (Table.set TCELL (get_item e 0) (get_item e 1))
          (set! i (+ i 1))
        })
    }))
(init_tcell)

;; 怪物属性表 id -> (生命 攻击 防御 金币 经验 名字)（逐条照抄上游 MonsterData.java）
(define MONS (Table.make))
(Table.set MONS 40  '(50 20 1 1 1 "绿头怪"))
(Table.set MONS 41  '(70 15 2 2 2 "红头怪"))
(Table.set MONS 42  '(100 20 5 3 3 "小蝙蝠"))
(Table.set MONS 43  '(200 35 10 5 5 "青头怪"))
(Table.set MONS 44  '(110 25 5 5 4 "骷髅人"))
(Table.set MONS 45  '(150 40 20 8 6 "骷髅士兵"))
(Table.set MONS 46  '(300 75 45 13 10 "兽面人"))
(Table.set MONS 47  '(450 150 90 22 19 "初级卫兵"))
(Table.set MONS 48  '(150 65 30 10 8 "大蝙蝠"))
(Table.set MONS 49  '(550 160 90 25 20 "红蝙蝠"))
(Table.set MONS 50  '(1300 300 150 40 35 "白衣武士"))
(Table.set MONS 51  '(700 250 125 32 30 "怪王"))
(Table.set MONS 52  '(500 400 260 47 45 "红衣法师"))
(Table.set MONS 53  '(15000 1000 1000 100 100 "红衣魔王"))
(Table.set MONS 54  '(850 350 200 45 40 "金甲卫士"))
(Table.set MONS 55  '(900 750 650 77 70 "金甲队长"))
(Table.set MONS 56  '(400 90 50 15 12 "骷髅队长"))
(Table.set MONS 57  '(1500 830 730 80 70 "灵法师"))
(Table.set MONS 58  '(1200 980 900 88 75 "灵武士"))
(Table.set MONS 59  '(30000 1700 1500 250 220 "冥灵魔王"))
(Table.set MONS 60  '(250 120 70 20 17 "麻衣法师"))
(Table.set MONS 61  '(2000 680 590 70 65 "冥战士"))
(Table.set MONS 62  '(2500 900 850 84 75 "冥队长"))
(Table.set MONS 63  '(125 50 25 10 7 "初级法师"))
(Table.set MONS 64  '(100 200 110 30 25 "高级法师"))
(Table.set MONS 65  '(500 115 65 15 15 "石头怪人"))
(Table.set MONS 66  '(900 450 330 50 50 "兽面战士"))
(Table.set MONS 67  '(1200 620 520 65 75 "双手剑士"))
(Table.set MONS 68  '(1250 500 400 55 55 "冥卫兵"))
(Table.set MONS 69  '(1500 560 460 60 60 "高级卫兵"))
(Table.set MONS 70  '(3100 1150 1050 92 80 "影子战士"))
(Table.set MONS 188 '(99999 5000 4000 0 0 "血影"))
(Table.set MONS 198 '(99999 9999 5000 0 0 "魔龙"))

;; 商店标题与选项（顺序/价格照抄上游 ShopUtil.shop 的 case 0..5）
(define SHOP_TITLES '("神秘商店" "神秘老人" "商人" "神秘商店" "商人" "神秘老人"))
(define SHOP_ROWS
  '(
    ("增加 800 生命（25 金）" "增加 4 点攻击（25 金）" "增加 4 点防御（25 金）" "离开商店")
    ("提升一级（100 经验）" "增加 5 点攻击（30 经验）" "增加 5 点防御（30 经验）" "离开")
    ("买 1 把黄钥匙（10 金）" "买 1 把蓝钥匙（50 金）" "买 1 把红钥匙（100 金）" "离开")
    ("增加 4000 生命（100 金）" "增加 20 点攻击（100 金）" "增加 20 点防御（100 金）" "离开商店")
    ("卖出黄钥匙（得 7 金）" "卖出蓝钥匙（得 35 金）" "卖出红钥匙（得 70 金）" "离开")
    ("提升三级（270 经验）" "增加 17 点攻击（95 经验）" "增加 17 点防御（95 经验）" "离开")
  ))

;; 剧情文本（按上游 DialoguesBean 精简重排；\n 由排版器折行）
(define TXT_FAIRY1
  "你醒了。\n我是这座魔塔的守护仙子。\n你被小怪打昏，剑也被他们抢走了；公主还在塔里，凭你现在的力量打不过他们。\n先拿上这三把钥匙吧。你的剑在三楼，盾在五楼，幸运十字架在七楼。把它带回来，我便把力量借给你——只有我的魔力才能打开二十一层之门。")
(define TXT_FAIRY2
  "你把十字架带回来了！\n现在我把力量借给你：\n生命、攻击、防御各提升三分之一。\n记住：没有足够的实力，不要去二十一层。")
(define TXT_FAIRY3 "找到中间镶着红宝石的十字架，带回来给我。")
(define TXT_PRINCESS
  "勇士，你终于来了！\n谢谢你救我出去。")
(define TXT_HELP
  "移动：方向键/WASD/滑动\n点相邻格交互 · 点远处格自动寻路\n寻路在门/道具/怪物/NPC 前停下\nJ跳跃 · L预测（罗盘/圣光徽）\n「保存」存进度 · 「特殊」拉满\n神榔开18层路；杀21层魔王\n\n门要钥匙；宝石加攻防，血瓶加生命，飞羽升级，剑盾加攻防，金块换金币。\n损失≥当前生命的怪物会拦住你。")

;; ============================================================================
;; 全局状态
;; ============================================================================

;; 关卡：27*121 个数字的**可变**副本（每次新开局从 MAPS 深拷贝）
(define lv '())

(define floor 0)      ; 当前楼层（0..26）
(define maxfloor 0)   ; 到达过的最高楼层（跳跃面板用）
(define prow 5)       ; 玩家所在行（0..10）
(define pcol 9)       ; 玩家所在列
(define facing 0)     ; 0 下 1 左 2 右 3 上

(define level 1)
(define hp 1000)
(define atk 10)
(define def 10)
(define money 0)
(define exp 0)
(define ykey 0)
(define bkey 0)
(define rkey 0)

;; 特殊道具（上游 ItemsBean）
(define it_cross 0)
(define it_forecast 0)
(define it_jump 0)
(define it_hammer 0)
(define fairy_done 0)
(define fairy_power 0)
(define sword15 0)    ; 15 楼老人的圣光剑（一次性）
(define shield15 0)   ; 15 楼商人的星光盾（一次性）
(define won 0)

;; ---- 特殊模式（可开关的作弊开关）----
;; 开启时把 攻击/防御/金币 一次拉满（同时给足三色钥匙，免得买完钥匙又掉档）；
;; 关闭时撤销**本次拉满加的增量**并恢复开启前的数值——因此再开关不会无限刷钱。
;; 只改数值，不删怪、不自动开门、不自动拾取：怪物仍然按原规则打（只是成本几乎为零）。
(define cheat_on 0)
(define cheat_da 0)   ; 本次开启增加的攻击
(define cheat_dd 0)   ; …防御
(define cheat_dm 0)   ; …金币
(define cheat_dy 0)   ; …黄钥匙
(define cheat_db 0)   ; …蓝钥匙
(define cheat_dr 0)   ; …红钥匙

(define CHEAT_ATK 10000)   ; 超过最高怪防（魔龙 5000）→ 任何怪都能打
(define CHEAT_DEF 10000)   ; 超过最高怪攻（魔龙 9999）→ 任何怪都零损
(define CHEAT_MONEY 99999)
(define CHEAT_KEY 99)

;; 渲染脏标记（分块重绘：地图 121 张图每帧重画太贵，只在真变化时重画）
(define d_map 1)
(define d_pan 1)
(define d_str 1)
(define d_mdl 0)

;; 动画帧（0/1）与切换时刻
(define frame 0)
(define anim_at 0)

;; 消息
(define msg "")
(define toast "")
(define toast_until 0)

;; 计时
(define t0 0)
(define last_sec -1)
(define time_str "00:00")

;; 模态框：0 无 / 1 文本 / 2 菜单 / 3 战斗
(define mkind 0)
(define m_title "")
(define m_lines '())
(define m_page 0)
(define m_pages 0)
(define m_pg 11)      ; 文本页一页多少行（预测页用 7 行 = 一只怪物）
(define m_rows '())
(define m_data '())
(define m_sel 0)
(define m_act 0)      ; 1 跳跃 / 2 商店 / 3 重开
(define shop_id 0)

;; 战斗状态
(define bm_id 0)
(define bm_name "")
(define bm_hp 0)
(define bm_hp0 0)
(define bm_php 0)
(define bm_php0 0)
(define bm_dp 0)      ; 玩家每回合对怪物的净伤害
(define bm_dm 0)      ; 怪物每回合对玩家的净伤害
(define bm_row 0)
(define bm_col 0)
(define bm_t0 0)
(define bm_left 0)    ; 剩余回合
(define bm_i 0)

;; 触屏状态
(define tprev 0)
(define tgest 0)
(define tdrag 0)
(define tdx0 0)
(define tdy0 0)
(define tpress_x 0)
(define tpress_y 0)
(define tlx 0)
(define tly 0)

;; 键盘
(define kc 0)
(define rep_dir 0)     ; 当前按住的移动方向（0=无）：支持"按住连走"
(define rep_at 0)      ; 下一次连走的时刻（ms）

;; 排版/绘制临时量
(define rr 0) (define cc 0) (define tid 0)
(define sx 0) (define sy 0)
(define ddx 0) (define ddy 0)

;; 折行缓冲（wrap_text 的输出与中间行）
(define wrap_out '())
(define split_out '())

(define _timer 0)
(define cur_tick TICK_MS)   ; 当前定时器周期（set_tick 的幂等判据）

;; 换定时器周期（幂等：值没变就不动）。文件选择器要 60Hz 才跟手，其余时间用 33ms；
;; 上游运行时**同一进程只触发一个定时器回调**，所以这里换的是同一枚定时器。
(define set_tick
  (lambda (ms)
    (if (== ms cur_tick)
        #f
        {
          (System.clear_interval _timer)
          (set! _timer (System.set_interval ms tick))
          (set! cur_tick ms)
        })))

;; 存档 / 载入
(define fp_on 0)            ; 1 = 文件选择器正占用屏幕与输入
(define tk_i 0)             ; 存档文本的 token 游标
(define tk_n 0)
(define tk_toks '())

;; ============================================================================
;; 小工具
;; ============================================================================

;; 现造一个可变空表。**必须**这样建：`'()`/'(1 2 3) 这类 quote 字面量是编译期静态对象，
;; 就地 push/set_item! 会永久改动那个共享对象（后果：下一次 reset 拿到的是"已经装过
;; 内容"的表——本 App 的对话框文本曾经因此翻倍）。见 app/lib/button.scm 的同款说明。
(define newl
  (lambda ()
    (cdr '(0))))

;; ---- 版面换算与字模度量 ----------------------------------------------------
;; 解释器没有 min/max；算术恒二元。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rint (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（厚度量；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rint (* (* 1.0 n) K)) 1))))

;; 文本实测宽度（按当前界面字号 UF；宿主在非基准档位下会用比例字体，不能按等宽估算）
(define twp (lambda (s) (Gfx.text_width_px UF s)))

;; 字模度量：行高 / 墨迹高（墨高 = CJK「中」的基线上高 + 基线下深，与 gomoku/nanochat 同口径）
(define lh_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi (rint (get_item fi 2)) 1) fb)))
(define ink_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 20013 = U+4E2D「中」
    (if (list? gm) (maxi (rint (+ (get_item gm 1) (get_item gm 2))) 1) fb)))
;; 一行文字在 [y, y+h) 里垂直居中后的**墨迹顶**（draw_text_px 的 y 就是墨迹顶）
(define vcen (lambda (y h) (+ y (Math.floor (/ (- h UINK) 2.0)))))

(define pad2
  (lambda (v)
    (if (< v 10)
        (String.concat "0" (String.atom_to_string v))
        (String.atom_to_string v))))

;; 画一行（超宽则逐字截断，末尾加省略号；用于消息条 / 面板标题 / 按钮标签）
(define draw_text_clip
  (lambda (s x y maxw r g b)
    (if (<= (twp s) maxw)
        (Gfx.draw_text_px UF s x y r g b)
        {
          (define n (String.length s))
          (define i 0)
          (define w 0)
          (define cw 0)
          (define evw (Gfx.text_width_px UF "…"))
          (define go 1)
          (while (and (< i n) (== go 1))
            {
              (set! cw (Gfx.text_width_px UF (String.charAt s i)))
              (if (> (+ (+ w cw) evw) maxw)
                  (set! go 0)
                  {
                    (Gfx.draw_text_px UF (String.charAt s i) (+ x w) y r g b)
                    (set! w (+ w cw))
                  })
              (set! i (+ i 1))
            })
          (Gfx.draw_text_px UF "…" (+ x w) y r g b)
        })))

;; 右对齐画一段（数字/时间）
(define draw_text_r
  (lambda (s right y r g b)
    (Gfx.draw_text_px UF s (- right (twp s)) y r g b)))

;; 数值右对齐（非负整数；统一取整以免浮点尾巴）
(define draw_int_r
  (lambda (v right y r g b)
    (draw_text_r (String.atom_to_string (Math.floor v)) right y r g b)))

(define in_rect
  (lambda (px py rx ry rw rh)
    (and (and (>= px rx) (< px (+ rx rw)))
         (and (>= py ry) (< py (+ ry rh))))))

;; 从图块图集裁一格并缩放到 (x,y,w,h)：frame 0/1（失败返回 #f）
(define draw_tile_cell
  (lambda (id fr x y w h)
    {
      (define slot (Table.get TCELL id))
      (define col 0)
      (define row 0)
      (if (number? slot)
          {
            (set! col (mod slot SHEET_COLS))
            (set! row (Math.floor (/ slot (* 1.0 SHEET_COLS))))
            (Gfx.draw_image_region SHEET
                                   (* col SHEET_PX)
                                   (* (+ row (* fr SHEET_ROWS)) SHEET_PX)
                                   SHEET_PX SHEET_PX
                                   x y w h)
          }
          #f)
    }))

;; 当前动画帧的图块
(define draw_tile
  (lambda (id x y w h)
    (draw_tile_cell id frame x y w h)))

;; 玩家四向精灵（0 下 1 左 2 右 3 上）：player.png 横排 4 格
(define draw_player
  (lambda (dir x y w h)
    (Gfx.draw_image_region PLAYER_SHEET
                           (* dir PLAYER_PX) 0
                           PLAYER_PX PLAYER_PX
                           x y w h)))

;; 一局新游戏的说明消息（放得进消息条就走消息条，否则另开浮条）
(define say
  (lambda (s)
    {
      (set! msg s)
      (if (> (twp s) MSGW)
          {
            (set! toast s)
            (set! toast_until (+ (System.timestamp) MSG_MS))
            (set! d_map 1)
          }
          {
            (set! toast "")
            (set! toast_until 0)
            (set! d_map 1)
          })
      (set! d_str 1)
      (set! d_mdl 1)
    }))

;; ============================================================================
;; 文本排版（折行/分页）——只在打开对话框时调用，不在每拍里造字符串
;; ============================================================================

;; 按 '\n' 切成行
(define split_nl
  (lambda (s)
   {
      (define i 0)
      (define n (String.length s))
      (define cur "")
      (set! split_out (newl))
      (while (< i n)
        {
          (if (String.equals (String.charAt s i) "\n")
              {
                (push split_out cur)
                (set! cur "")
              }
              (set! cur (String.concat cur (String.charAt s i))))
          (set! i (+ i 1))
        })
      (push split_out cur)
      split_out
    }))

;; 不该出现在行首的标点（折行时宁可让上一行超出一格）
(define no_start_cp
  (lambda (cp)
    (or (or (== cp 12290) (== cp 12288))     ; 。　
        (or (== cp 65292) (== cp 65281))     ; ，！
        (or (== cp 65311) (== cp 65289))     ; ？
        (or (== cp 12289) (== cp 12539))     ; 、・
        (or (== cp 65307) (== cp 65294))     ; ；．
        (or (== cp 8230) (== cp 8212)))))    ; …—

;; 折一行到 maxw（像素）。逐字宽度交宿主实测（全角/半角与比例字体都对）：
;; 只在打开对话框/浮条时跑，不在每拍里跑，所以每字一次 native 调用的代价可接受。
(define wrap_one
  (lambda (s maxw)
    {
      (define i 0)
      (define n (String.length s))
      (define cur "")
      (define w 0)
      (define cwv 0)
      (while (< i n)
        {
          (set! cwv (Gfx.text_width_px UF (String.charAt s i)))
          (if (and (> w 0) (> (+ w cwv) maxw) (not (no_start_cp (String.charCodeAt i s))))
              {
                (push wrap_out cur)
                (set! cur "")
                (set! w 0)
              }
              #f)
          (set! cur (String.concat cur (String.charAt s i)))
          (set! w (+ w cwv))
          (set! i (+ i 1))
        })
      (push wrap_out cur)
    }))

;; 折行后的行表
(define wrap_text
  (lambda (s maxw)
    {
      (define raw "")
      (define i 0)
      (set! wrap_out (newl))
      (set! split_out (split_nl s))
      (set! i 0)
      (while (< i (length split_out))
        {
          (set! raw (get_item split_out i))
          (wrap_one raw maxw)
          (set! i (+ i 1))
        })
      wrap_out
    }))

;; ============================================================================
;; 版面现算（boot 一次；从后台/设置页回来时再算一次——用户可能先去改了字号）
;; ============================================================================

(define FIT 1)   ; 当前版面是否装得下（布局收缩循环的判据）

;; 面板里两列按钮的宽度下限（标签 + 两侧内衬放得下）
(define btn_w_need
  (lambda ()
    (maxi (u 46)
          (maxi (maxi (+ (twp "预测") (* 2 (u 3))) (+ (twp "跳跃") (* 2 (u 3))))
                (maxi (+ (twp "帮助") (* 2 (u 3))) (+ (twp "保存") (* 2 (u 3))))))))

;; 面板内容所需宽度：属性行 / 钥匙行 / 道具槽 / 三行按钮（取最大者）
(define panel_need_w
  (lambda ()
    {
      (define need 0)
      (define w 0)
      ;; 属性行：左内衬 + 最宽标签 + 间隙 + 最宽数值 + 右内衬
      (set! need (+ (+ (+ (+ (u 4) (twp "经验")) (u 4)) (twp "99999")) (u 6)))
      ;; 钥匙行：左内衬 + 小图标 + 间隙 + 两位数字 + 右内衬
      (set! w (+ (+ (+ (+ (u 6) KICON) (u 4)) (twp "99")) (u 6)))
      (if (> w need) (set! need w) #f)
      ;; 道具槽：左内衬 + 四槽 + 三间隙 + 右内衬
      (set! w (+ (+ (+ (u 4) (* 4 SLOTSZ)) (* 3 (u 6))) (u 4)))
      (if (> w need) (set! need w) #f)
      ;; 三行按钮：两列（两侧内衬 + 中间间隙）/ 整行（两侧内衬）
      (set! w (+ (+ (* 2 (u 2)) (* 2 (btn_w_need))) (u 4)))
      (if (> w need) (set! need w) #f)
      (set! w (+ (+ (twp "特殊·关") (* 2 (u 3))) (* 2 (u 2))))
      (if (> w need) (set! need w) #f)
      need
    }))

;; 按当前 UF 现算**全部**几何（幂等；布局收缩循环里反复调用）
(define layout_calc
  (lambda ()
    {
      (define cap 0)
      (define ah 0)
      (define jw 0)
      (define bw 0)
      (set! FIT 1)
      ;; ---- ① 字号度量 ----
      (set! ULH (lh_of UF 15))
      (set! UINK (ink_of UF 11))
      (set! LW (maxi (rint K) 1))
      ;; ---- ② 面板行量（全部由 UF 派生）----
      (set! ROWSTEP (maxi (u 15) (+ UINK (u 3))))
      (set! KEYSTEP (maxi (u 14) (+ UINK (u 2))))
      (set! SLOTSZ (maxi (u 16) (+ UINK (u 4))))
      (set! BTNH (maxi (u 16) (+ UINK (u 4))))
      (set! BTNGAP (u 4))
      (set! KICON (maxi (mini (u 12) UINK) 5))                     ; 小图标不超过墨高
      (set! TITLEY (u 3))
      (set! STATY (maxi (u 20) (+ (+ EX.btn_y EX.btn_h) (u 1))))   ; 不压右上「退出」按钮
      (set! KEYY (+ STATY (* 6 ROWSTEP)))
      ;; ---- ③ 面板宽（受屏宽上限约束）→ 左栏宽 ----
      (set! cap (maxi (Math.floor (* 0.60 (* 1.0 SW))) 24))
      (set! PANW (maxi (u 100) (panel_need_w)))
      (if (> PANW cap) { (set! PANW cap) (set! FIT 0) } #f)
      (set! PANX (- SW PANW))
      (set! LCOLW PANX)
      ;; ---- ④ 消息条 + 地图（正方形，在左栏内水平+竖直居中）----
      (set! STRIPH (maxi (u 20) (+ ULH (u 4))))
      (set! STRIPY (- SH STRIPH))
      (set! ah (- SH STRIPH))
      (set! TILE (mini (Math.floor (/ (* 1.0 LCOLW) 11.0))
                       (Math.floor (/ (* 1.0 ah) 11.0))))
      (if (< TILE 4) (set! TILE 4) #f)
      (if (< TILE 8) (set! FIT 0) #f)
      (set! MAPW (* 11 TILE))
      (set! MAPH MAPW)
      (set! DRAG_PX (maxi (rint (* 0.7 TILE)) 6))   ; 滑动阈值：0.7 格（基准 14px）
      (set! MX (Math.floor (/ (* 1.0 (- LCOLW MAPW)) 2.0)))
      (set! MY (Math.floor (/ (* 1.0 (- ah MAPH)) 2.0)))
      ;; 消息条：计时的宽度实测（5 个半角字符），其余全部给消息
      (set! MSGW (- (- (- MAPW (u 4)) (twp time_str)) (+ (u 4) (u 4))))
      (if (< MSGW 24) (set! MSGW 24) #f)
      ;; ---- ⑤ 面板纵向：属性/钥匙贴顶，道具槽 + 三行按钮贴底 ----
      (set! BTNWF (- PANW (* 2 (u 2))))
      (set! bw (Math.floor (/ (* 1.0 (- PANW (+ (* 2 (u 2)) (u 4)))) 2.0)))
      (set! BTNW (maxi (btn_w_need) bw))
      (if (> (+ (+ (* 2 BTNW) (* 2 (u 2))) (u 4)) PANW) (set! FIT 0) #f)
      (set! BTNY2 (- SH (+ (u 8) BTNH)))
      (set! BTNY1 (- BTNY2 (+ BTNH BTNGAP)))
      (set! BTNY0 (- BTNY1 (+ BTNH BTNGAP)))
      (set! SLOTY (maxi (+ (+ (+ (+ STATY (* 6 ROWSTEP)) (* 2 KEYSTEP)) UINK) (u 4))
                        (- BTNY0 (+ SLOTSZ (u 4)))))
      ;; 竖向真的排不下（大字号 + 小屏）：整行道具槽不画（拿到道具时会走消息/浮条提示），
      ;; 保证「钥匙行 / 道具槽 / 三行按钮」永不互相重叠。
      (if (> (+ SLOTY SLOTSZ) BTNY0) { (set! SLOTY BTNY0) (set! SLOTSZ 0) } #f)
      (if (> (+ (+ KEYY (* 2 KEYSTEP)) UINK) BTNY0) (set! FIT 0) #f)   ; 钥匙行压到按钮才算装不下
      ;; ---- ⑥ 模态框（盖住地图区域，四周内缩 u(2)）----
      (set! MDX (+ MX (u 2)))
      (set! MDY (+ MY (u 2)))
      (set! MDW (- MAPW (* 2 (u 2))))
      (set! MDH (- MAPH (* 2 (u 2))))
      (set! MDTY (+ MDY (u 6)))
      (set! MDLX (+ MDX (u 8)))
      (set! MDLY (+ MDY (u 22)))
      (set! MDLW (- MDW (u 16)))
      (set! MDTX (+ MDX (u 10)))
      (set! MDT0 (+ MDY (u 30)))
      (set! MDWRAP (- MDW (u 22)))
      (set! TOASTWRAP (- MDW (u 20)))
      (set! MDFOOT (- (+ MDY MDH) (+ UINK (u 4))))
      ;; 一页行数：末行墨迹底不压页脚行
      (set! MDPG (maxi (+ (Math.floor (/ (* 1.0 (- (- (- MDFOOT (u 2)) MDT0) UINK))
                                        (* 1.0 ULH))) 1) 3))
      (if (> (+ MDT0 (* 3 ULH)) MDFOOT) (set! FIT 0) #f)
      ;; 菜单行（跳跃 / 商店 / 重开 / 存档询问）
      (set! MDRH (maxi (u 20) (+ UINK (u 6))))
      (set! MDRSTEP (+ MDRH (u 2)))
      (set! MDRY0 (+ MDY (u 32)))
      (set! MDNOTE (- MDFOOT (* 2 ULH)))
      (if (> (+ MDRY0 (* 4 MDRSTEP)) MDNOTE) (set! FIT 0) #f)
      ;; 跳跃网格：7 列，列距由模态框宽度现算（末列不带尾间隙，故先补 u(1) 再整除）
      (set! jw (Math.floor (/ (* 1.0 (+ (- MDW (+ (u 10) (u 4))) (u 1))) 7.0)))
      (set! JGW (maxi jw (+ (u 1) 2)))
      (set! JGX (+ MDX (u 10)))
      (set! JGY (+ MDY (u 38)))
      (set! JGH (maxi (u 26) (+ UINK (u 12))))
      (if (> (+ JGY (* 4 JGH)) MDFOOT) (set! FIT 0) #f)
      ;; 战斗页（自上而下顺序排布，最后一行「预测损失」不压模态框底）
      (set! BIYX (+ MDX (u 10)))
      (set! BIYY (+ MDY (u 28)))
      (set! BICON (u 44))
      (set! BIX (+ BIYX (+ BICON (u 10))))
      (set! BROWH (maxi (u 16) (+ UINK (u 4))))
      (set! BBARW (- MDW (u 20)))
      (set! BBARH (maxi (u 10) 4))
      (set! BLAB1 (+ (+ BIYY (* 4 BROWH)) (u 6)))
      (set! BBAR1 (+ BLAB1 (u 16)))
      (set! BVAL1 (+ (+ BBAR1 BBARH) (u 4)))
      (set! BLAB2 (+ BVAL1 (u 16)))
      (set! BBAR2 (+ BLAB2 (u 16)))
      (set! BVAL2 (+ (+ BBAR2 BBARH) (u 4)))
      (set! BFOOT (+ BVAL2 (u 20)))
      (if (> (+ BFOOT UINK) (+ MDY MDH)) (set! FIT 0) #f)
    }))

;; 诊断行（e2e 探针据此核对版面，不必自己重算公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[mtower] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display K)
      (display " uf=") (display UF) (display " pm=") (display PM)
      (display " lh=") (display ULH) (display " ink=") (display UINK)
      (display " lw=") (display LW) (display " fit=") (display FIT)
      (display " lcolw=") (display LCOLW)
      (display " tile=") (display TILE)
      (display " map=") (display MX) (display ",") (display MY) (display ",")
      (display MAPW) (display ",") (display MAPH)
      (display " strip=") (display STRIPY) (display ",") (display STRIPH)
      (display " msgw=") (display MSGW)
      (display " panel=") (display PANX) (display ",") (display PANW)
      (display " prow=") (display TITLEY) (display ",") (display STATY) (display ",")
      (display ROWSTEP) (display ",") (display KEYY) (display ",")
      (display KEYSTEP) (display ",") (display KICON)
      (display " slot=") (display SLOTY) (display ",") (display SLOTSZ)
      (display " btn=") (display BTNW) (display ",") (display BTNH) (display ",")
      (display BTNGAP) (display ",") (display BTNY0) (display ",")
      (display BTNY1) (display ",") (display BTNY2) (display ",") (display BTNWF)
      (display " modal=") (display MDX) (display ",") (display MDY) (display ",")
      (display MDW) (display ",") (display MDH)
      (display " mdrow=") (display MDTY) (display ",") (display MDLX) (display ",")
      (display MDLY) (display ",") (display MDLW)
      (display " mdbody=") (display MDTX) (display ",") (display MDT0) (display ",")
      (display MDWRAP) (display ",") (display MDFOOT) (display ",") (display MDPG)
      (display " menu=") (display MDRY0) (display ",") (display MDRH) (display ",")
      (display MDRSTEP) (display ",") (display MDNOTE)
      (display " jump=") (display JGX) (display ",") (display JGY) (display ",")
      (display JGW) (display ",") (display JGH)
      (display " battle=") (display BIYX) (display ",") (display BIYY) (display ",")
      (display BICON) (display ",") (display BIX) (display ",") (display BROWH)
      (display ",") (display BBAR1) (display ",") (display BVAL1) (display ",")
      (display BBAR2) (display ",") (display BVAL2) (display ",") (display BFOOT)
      (display " toastw=") (display TOASTWRAP)
      (display " ex=") (display EX.btn_w) (display ",") (display EX.btn_h) (display ",")
      (display EX.btn_margin) (display ",") (display EX.btn_y) (display ",")
      (display (EX.bx))
      (newline)
    }))

;; 版面初始化：读画布 + 语义字号 → K → 逐 px 收小 UF 直到装得下（下限 8px）
(define layout_init
  (lambda ()
    {
      (define pxm 12)
      (define kx 0.0)
      (define ky 0.0)
      (define kf 0.0)
      (set! SW (maxi (rint (Gfx.width)) 1))
      (set! SH (maxi (rint (Gfx.height)) 1))
      (set! pxm (maxi (rint (Gfx.font_role_px 1)) 8))
      (set! kx (/ (* 1.0 SW) DW_BASE))
      (set! ky (/ (* 1.0 SH) DH_BASE))
      ;; 字号比分辨率档位大时把 K 抬起来（控件跟字一起长），但不高于屏高比例
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) 1.0))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      (set! PM (mini pxm 48))
      (set! UF PM)
      (layout_calc)
      (while (and (> UF 8) (== FIT 0))
        {
          (set! UF (- UF 1))
          (layout_calc)
        })
      (diag_layout)
    }))

;; 字号/画布变了就重算 + 重绘（从设置页/后台回来时由 exit.scm 调用）
(define relayout
  (lambda ()
    {
      (layout_init)
      (redraw_all)
    }))

;; ============================================================================
;; 关卡数据
;; ============================================================================

(define tile_get
  (lambda (r c)
    (get_item lv (+ (* floor 121) (+ (* r 11) c)))))

(define tile_set
  (lambda (r c v)
    (set_item! lv (+ (* floor 121) (+ (* r 11) c)) v)))

;; 从 MAPS 深拷贝一份可变的关卡（上游数据仍留在模块里，可随时新开局）
(define build_lv
  (lambda ()
    {
      (define fi 0)
      (define ci 0)
      (define fl '())
      (set! lv (newl))
      (while (< fi N_FLOORS)
        {
          (set! fl (get_item MAPS fi))
          (set! ci 0)
          (while (< ci 121)
            {
              (push lv (+ 0 (get_item fl ci)))
              (set! ci (+ ci 1))
            })
          (set! fi (+ fi 1))
        })
    }))

(define monster_of
  (lambda (id)
    (Table.get MONS id)))

(define is_monster
  (lambda (id)
    (if (== (typeof (Table.get MONS id)) "handle") #t #f)))

;; ============================================================================
;; 规则：预测 / 战斗
;; ============================================================================

;; 打它的预测损失；#f 表示打不过（攻击力不超过它的防御）
(define forecast
  (lambda (id)
    {
      (define m (monster_of id))
      (define mhp (get_item m 0))
      (define matk (get_item m 1))
      (define mdef (get_item m 2))
      (if (<= atk mdef)
          #f
          (if (>= def matk)
              0
              (* (Math.floor (/ mhp (- atk mdef))) (- matk def))))
    }))

(define battle_start
  (lambda (id r c)
    {
      (define m (monster_of id))
      (define mhp (get_item m 0))
      (define matk (get_item m 1))
      (define mdef (get_item m 2))
      (set! bm_id id)
      (set! bm_name (get_item m 5))
      (set! bm_hp0 mhp)
      (set! bm_hp mhp)
      (set! bm_php0 hp)
      (set! bm_php hp)
      (set! bm_dp (- atk mdef))
      (set! bm_dm (if (> matk def) (- matk def) 0))
      (set! bm_row r)
      (set! bm_col c)
      (set! bm_t0 (System.timestamp))
      (set! m_title "战斗")
      ;; 回合数 = ceil(mhp / 每回合净伤害)；每拍推进约 1/6，最多 6 拍演完
      (set! bm_left (Math.ceil (/ mhp bm_dp)))
      (set! bm_i 0)
      (set! mkind 3)
      (set! d_mdl 1)
      (display "MTMODAL kind=3 title=战斗 ") (display bm_name) (newline)
    }))

(define battle_finish
  (lambda ()
    {
      (define m (monster_of bm_id))
      (define s "")
      (set! hp bm_php)
      (set! money (+ money (get_item m 3)))
      (set! exp (+ exp (get_item m 4)))
      (tile_set bm_row bm_col 0)
      (set! prow bm_row)
      (set! pcol bm_col)
      (set! mkind 0)
      (set! d_map 1)
      (set! d_pan 1)
      (set! d_str 1)
      (set! s (String.concat "击败 " (String.concat bm_name "！")))
      (set! s (String.concat s "金币 +"))
      (set! s (String.concat s (String.atom_to_string (get_item m 3))))
      (set! s (String.concat s " 经验 +"))
      (set! s (String.concat s (String.atom_to_string (get_item m 4))))
      (say s)
      (if (and (== floor 21) (== bm_id 59))
          {
            (tile_set 1 4 13)
            (display "MTSTORY boss21=dead") (newline)
            (open_text "冥灵魔王" "啊……怎么可能，我怎么可能会被你打败！\n不，不要这样……\n\n公主还在第18层等你，回去接她吧。")
          }
          #f)
      (display "MTBATTLE id=") (display bm_id)
      (display " hp=") (display hp)
      (display " money=") (display money)
      (display " exp=") (display exp) (newline)
      (if (<= hp 0) (open_dead) #f)
    }))

;; 一拍战斗推进：每拍结算 chunk 个回合（玩家先手，怪物 HP<=0 后不再反击）
(define battle_step
  (lambda ()
    {
      (define chunk 0)
      (if (< (- (System.timestamp) bm_t0) 140)
          #f
          {
            (set! chunk (Math.ceil (/ (+ bm_left 5) 6)))
            (if (< chunk 1) (set! chunk 1) #f)
            (set! bm_i 0)
            (while (and (< bm_i chunk) (> bm_hp 0))
              {
                (set! bm_hp (- bm_hp bm_dp))
                (if (> bm_hp 0)
                    (set! bm_php (- bm_php bm_dm))
                    #f)
                (set! bm_left (- bm_left 1))
                (set! bm_i (+ bm_i 1))
              })
            (set! d_mdl 1)
            (if (<= bm_hp 0) (battle_finish) #f)
          })
    }))

;; ============================================================================
;; 规则：交互（逐条对照上游 MTGame.interaction）
;; ============================================================================

;; 上游的坐标对是 (列, 行)：initPos/finPos 与 move(cx, cy) 的 cx 是列、cy 是行
(define set_pos_pair
  (lambda (pos)
    {
      (set! pcol (get_item pos 0))
      (set! prow (get_item pos 1))
      (set! d_map 1)
    }))

;; 落到第 nf 层：优先用上游 initPos（(列,行)）；24/25/26 层没有 initPos 项，
;; 改用 301/302/305 暗道各自的落点（见 special_stair）。
(define place_on_floor
  (lambda (nf)
    {
      (define pos (get_item INITPOS nf))
      (cond
        ((and (list? pos) (>= (length pos) 2)) (set_pos_pair pos))
        ((== nf 24) (move_to 1 5))
        ((== nf 25) (move_to 5 1))
        ((== nf 26) (move_to 10 5))
        (else (move_to 5 5)))
    }))

;; 下楼回到第 nf 层：用 finPos（上游最后一项是空表，回退到 place_on_floor）
(define place_on_floor_down
  (lambda (nf)
    {
      (define pos (get_item FINPOS nf))
      (if (and (list? pos) (>= (length pos) 2))
          (set_pos_pair pos)
          (place_on_floor nf))
    }))

(define move_to
  (lambda (r c)
    {
      (set! prow r)
      (set! pcol c)
      (set! d_map 1)
    }))

(define gain_key
  (lambda (kind n what)
    {
      (if (== kind 0) (set! ykey (+ ykey n)) #f)
      (if (== kind 1) (set! bkey (+ bkey n)) #f)
      (if (== kind 2) (set! rkey (+ rkey n)) #f)
      (set! d_pan 1)
      (say what)
    }))

;; 房间/道具拾取的通用收尾：格子清空 + 走上去
(define take_tile
  (lambda (r c)
    {
      (tile_set r c 0)
      (move_to r c)
    }))

;; 上楼（13）/下楼（14）与三个特殊楼梯
(define go_floor_up
  (lambda ()
    {
      (define nf (+ floor 1))
      (define pos '())
      (if (>= nf N_FLOORS)
          (say "已经是最高层了")
          {
            (set! floor nf)
            (cancel_walk)
            (if (> floor maxfloor) (set! maxfloor floor) #f)
            (place_on_floor floor)
            (set! d_map 1)
            (set! d_pan 1)
            (display "MTFLOOR floor=") (display floor) (newline)
            (say (String.concat "来到第 " (String.concat (String.atom_to_string floor) " 层")))
            (story_floor)
          })
    }))

(define go_floor_down
  (lambda ()
    {
      (define nf (- floor 1))
      (define pos '())
      (if (< nf 0)
          (say "已经是最底层了")
          {
            (set! floor nf)
            (cancel_walk)
            (place_on_floor_down floor)
            (set! d_map 1)
            (set! d_pan 1)
            (display "MTFLOOR floor=") (display floor) (newline)
            (say (String.concat "回到第 " (String.concat (String.atom_to_string floor) " 层")))
            (story_floor)
          })
    }))

;; 特殊楼梯（22/24/25/26 层的暗道）
(define special_stair
  (lambda (id)
    (cond
      ((== id 301) { (set! floor (+ floor 2)) (move_to 1 5) })   ; 22 -> 24，落 (列5,行1)
      ((== id 302) { (set! floor (+ floor 3)) (move_to 5 1) })   ; 22 -> 25，落 (列1,行5)
      ((== id 303) { (set! floor (- floor 2)) (move_to 9 5) })   ; 24 -> 22，落 (列5,行9)
      ((== id 304) { (set! floor (- floor 3)) (move_to 5 9) })   ; 25 -> 22，落 (列9,行5)
      (else        { (set! floor (+ floor 2)) (move_to 10 5) })) ; 305: 24 -> 26，落 (列5,行10)
    (if (> floor maxfloor) (set! maxfloor floor) #f)
    (set! d_map 1)
    (set! d_pan 1)
    (display "MTFLOOR floor=") (display floor) (newline)
    (say (String.concat "来到第 " (String.concat (String.atom_to_string floor) " 层")))
    (story_floor)))

;; 层里 26/27 号 NPC（老人/商人）对应哪个商店；不上商店的层返回 -1
(define npc_shop
  (lambda (id)
    (cond
      ((and (== id 26) (== floor 5)) 1)
      ((and (== id 26) (== floor 13)) 5)
      ((and (== id 26) (== floor 15)) 6)
      ((and (== id 26) (== floor 16)) 7)
      ((and (== id 27) (== floor 5)) 2)
      ((and (== id 27) (== floor 12)) 4)
      ((and (== id 27) (== floor 15)) 8)
      (else -1))))

;; 尝试走进 (r,c)
(define interact
  (lambda (r c)
    {
      (set! tid (tile_get r c))
      (cond
        ;; ---- 地面 / 可过的墙别名 ----
        ((or (== tid 0) (== tid 119))
         (take_tile r c))
        ((== tid 129) (take_tile r c))
        ((== tid 115) (take_tile r c))
        ;; ---- 门 ----
        ((== tid 2)
         (if (> ykey 0)
             { (set! ykey (- ykey 1)) (take_tile r c) (set! d_pan 1) (say "用黄钥匙开了门") }
             (say "需要黄钥匙")))
        ((== tid 3)
         (if (> bkey 0)
             { (set! bkey (- bkey 1)) (take_tile r c) (set! d_pan 1) (say "用蓝钥匙开了门") }
             (say "需要蓝钥匙")))
        ((== tid 4)
         (if (> rkey 0)
             { (set! rkey (- rkey 1)) (take_tile r c) (set! d_pan 1) (say "用红钥匙开了门") }
             (say "需要红钥匙")))
        ;; ---- 钥匙 ----
        ((== tid 6) { (take_tile r c) (gain_key 0 1 "得到一把黄钥匙！") })
        ((== tid 7) { (take_tile r c) (gain_key 1 1 "得到一把蓝钥匙！") })
        ((== tid 8) { (take_tile r c) (gain_key 2 1 "得到一把红钥匙！") })
        ((== tid 36) { (take_tile r c) (gain_key 0 1 "得到钥匙盒：三色钥匙各 +1")
                       (set! bkey (+ bkey 1)) (set! rkey (+ rkey 1)) (set! d_pan 1) })
        ;; ---- 宝石 / 血瓶 ----
        ((== tid 9)  { (take_tile r c) (set! def (+ def 3)) (set! d_pan 1)
                       (say "蓝宝石：防御 +3") })
        ((== tid 10) { (take_tile r c) (set! atk (+ atk 3)) (set! d_pan 1)
                       (say "红宝石：攻击 +3") })
        ((== tid 11) { (take_tile r c) (set! hp (+ hp 200)) (set! d_pan 1)
                       (say "小血瓶：生命 +200") })
        ((== tid 12) { (take_tile r c) (set! hp (+ hp 500)) (set! d_pan 1)
                       (say "大血瓶：生命 +500") })
        ;; ---- 楼层出入口 ----
        ((== tid 13) (go_floor_up))
        ((== tid 14) (go_floor_down))
        ((and (>= tid 301) (<= tid 305)) (special_stair tid))
        ;; ---- 飞羽 / 宝物 ----
        ((== tid 30) { (take_tile r c)
                       (set! level (+ level 1)) (set! hp (+ hp 1000))
                       (set! atk (+ atk 7)) (set! def (+ def 7)) (set! d_pan 1)
                       (say "小飞羽：等级 +1，生命 +1000，攻防 +7") })
        ((== tid 31) { (take_tile r c)
                       (set! level (+ level 3)) (set! hp (+ hp 3000))
                       (set! atk (+ atk 21)) (set! def (+ def 21)) (set! d_pan 1)
                       (say "大飞羽：等级 +3，生命 +3000，攻防 +21") })
        ((== tid 32) { (take_tile r c) (set! it_cross 1) (set! d_pan 1)
                       (say "得到幸运十字架！把它交给序章的仙子，她会提升你的能力。") })
        ((== tid 33) { (take_tile r c) (set! hp (* hp 2)) (set! d_pan 1)
                       (say "圣水瓶：生命值加倍！") })
        ((== tid 34) { (take_tile r c) (set! it_forecast 1) (set! d_pan 1)
                       (say "得到圣光徽：按 L（或面板「预测」）查看本层怪物。") })
        ((== tid 35) { (take_tile r c) (set! it_jump 1) (set! d_pan 1)
                       (say "得到风之罗盘：按 J（或面板「跳跃」）在到过的楼层间跳跃。") })
        ((== tid 38) { (take_tile r c) (set! it_hammer 1) (set! d_pan 1)
                       (say "得到星光神榔。") })
        ((== tid 39) { (take_tile r c) (set! money (+ money 300)) (set! d_pan 1)
                       (say "得到金块：金币 +300") })
        ;; ---- 剑 / 盾 ----
        ((== tid 71) { (take_tile r c) (set! atk (+ atk 10)) (set! d_pan 1) (say "得到铁剑：攻击 +10") })
        ((== tid 73) { (take_tile r c) (set! atk (+ atk 30)) (set! d_pan 1) (say "得到钢剑：攻击 +30") })
        ((== tid 75) { (take_tile r c) (set! atk (+ atk 120)) (set! d_pan 1) (say "得到圣光剑：攻击 +120") })
        ((== tid 76) { (take_tile r c) (set! def (+ def 10)) (set! d_pan 1) (say "得到铁盾：防御 +10") })
        ((== tid 78) { (take_tile r c) (set! def (+ def 30)) (set! d_pan 1) (say "得到钢盾：防御 +30") })
        ((== tid 80) { (take_tile r c) (set! def (+ def 120)) (set! d_pan 1) (say "得到星光盾：防御 +120") })
        ;; ---- 灵杖 ----
        ((== tid 202) { (take_tile r c) (say "得到炎之灵杖。") })
        ((== tid 203) { (take_tile r c) (say "得到心之灵杖。") })
        ;; ---- 商店 / NPC ----
        ((== tid 22)
         (cond
           ((== floor 3) (shop_open 0))
           ((== floor 11) (shop_open 3))
           (else (say "这里没有商店"))))
        ((== tid 24) (fairy_talk))
        ((== tid 25) (thief_talk r c))
        ((== tid 26) (npc_talk 26 r c))
        ((== tid 27) (npc_talk 27 r c))
        ((== tid 28) (princess_talk))
        ;; ---- 怪物 ----
        ((is_monster tid) (try_battle r c tid))
        ;; ---- 第18层星空：提示缺失的修路剧情 ----
        ((and (== floor 18) (== tid 20))
         (say "星空封住了中央区域。把星光神榔交给第4层的小偷修路。"))
        ;; ---- 其余（墙/石柱/护栏/火海/星空/壁画…）不可通过 ----
        (else (say (if (== tid 1) "一堵石墙" "过不去"))))
    }))

;; 打怪：预测损失不小于当前生命则拦住（上游同一判据）
(define try_battle
  (lambda (r c id)
    {
      (define d (forecast id))
      (cond
        ((not d) (say "打不过它（攻击力不足）"))
        ((>= d hp) (say "现在打它会没命，先去提升实力吧"))
        (else (battle_start id r c)))
    }))

(define try_step
  (lambda (dr dc)
    {
      (define nr (+ prow dr))
      (define nc (+ pcol dc))
      (cond
        ((< nr 0) #f)
        ((>= nr 11) #f)
        ((< nc 0) #f)
        ((>= nc 11) #f)
        (else
         {
           (if (< dr 0) (set! facing 3) #f)
           (if (> dr 0) (set! facing 0) #f)
           (if (< dc 0) (set! facing 1) #f)
           (if (> dc 0) (set! facing 2) #f)
           (set! d_map 1)
           (display "MTSTEP from=") (display prow) (display ",") (display pcol)
           (display " to=") (display nr) (display ",") (display nc)
           (display " tgt=") (display (tile_get nr nc)) (newline)
           (interact nr nc)
         }))
    }))

;; ============================================================================
;; 剧情补完：第 18 层隐藏地面、最终 Boss、第 2 层答谢
;; ============================================================================
;;
;; 上游 Java 版只留下了剧情文本，关键动作都没接线（DialoguesBean 里整段注释）。
;; 这里把它们补成可玩的闭环：
;;   星光神榔（第12层右上角 / 第16层老人）→ 第4层小偷杰克 → 修通第18层中央暗道
;;   → 两把红钥匙开门见公主 → 公主请你先杀第21层的冥灵魔王
;;   → 杀魔王后回第18层 → 通关结算。
;;
;; 剧情状态**不新增存档字段**：隐藏通道与 Boss 的生死都编码在图块差异里，旧存档直接可用。
;;   · 第18层 (8,5)/(9,5) 从星空 20 改成地面 0：形成下方走廊 → 中央区域的通道；
;;   · 第21层 (1,5) 原本是上楼 13，首次到这里换成冥灵魔王 59；击杀后该格变 0，
;;     并在旁边 (1,4) 生成上楼 13。保存这些图块差异就能记住"魔王已死"。

;; 读取/修改任意楼层的图块（tile_get/tile_set 只作用于当前层，这里需要跨层）
(define tile_raw
  (lambda (f r c)
    (get_item lv (+ (* f 121) (+ (* r 11) c)))))

(define tile_raw_set
  (lambda (f r c v)
    (set_item! lv (+ (* f 121) (+ (* r 11) c)) v)
    (set! d_map 1)))

(define path18_open
  (lambda ()
    (and (== (tile_raw 18 8 5) 0) (== (tile_raw 18 9 5) 0))))

;; 有星光神榔就修通隐藏地面；已经修通则什么都不做
(define open_hidden_18
  (lambda ()
    (if (and (== it_hammer 1) (not (path18_open)))
        {
          (tile_raw_set 18 8 5 0)
          (tile_raw_set 18 9 5 0)
          (display "MTSTORY open18") (newline)
          #t
        }
        #f)))

;; 第21层最终 Boss 是否已死（(1,5) 由 Boss 变成地面）
(define boss21_done
  (lambda ()
    (== (tile_raw 21 1 5) 0)))

;; 换层 / 读档后的剧情钩子
(define story_floor
  (lambda ()
    {
      (if (== floor 18)
          (if (open_hidden_18)
              (open_text "杰克" "哈，星光神榔果然好用！\n第十八层的隐藏地面已经修好了。\n带上两把红钥匙，去救公主吧！")
              (if (not (path18_open))
                  (say "中央被星空封住了。把星光神榔交给第4层的小偷，就能打开隐藏地面。")
                  #f))
          #f)
      (if (== floor 21)
          {
            ;; 第一次到第21层：把原上楼位置换成最终 Boss（上游 MapData 为测试直接放了楼梯）
            (if (== (tile_raw 21 1 5) 13)
                {
                  (tile_raw_set 21 1 5 59)
                  (open_text "冥灵魔王" "哈哈哈……\n以为蝶仙给了你力量，就能打败我？\n废话少说，去死吧！")
                }
                #f)
            ;; 已杀 Boss 但楼梯还没补上的旧存档：把上楼楼梯补在左边
            (if (and (boss21_done) (== (tile_raw 21 1 4) 20))
                (tile_raw_set 21 1 4 13)
                #f)
          }
          #f)
    }))

;; 第4层小偷杰克：拿到神榔就兑现修路的承诺
(define thief_talk
  (lambda (r c)
    {
      (take_tile r c)
      (if (open_hidden_18)
          (open_text "杰克" "哈，快看，我找到了什么！\n太好了，星光神榔果然在你这里。\n我这就帮你修好第十八层的路面——通道已经打开了！")
          (if (path18_open)
              (open_text "杰克" "第十八层的路已经修好了。\n带两把红钥匙去救公主吧！")
              (open_text "杰克" "你已经得救了！\n我叫杰克，是这附近有名的小偷。\n如果你能帮我找到一把嵌了红宝石的铁榔头（星光神榔），我就帮你打通第十八层的路。\n它就在第12层右上角；第16层的老人也知道它的下落。")))
    }))

;; ============================================================================
;; NPC / 剧情
;; ============================================================================

(define fairy_talk
  (lambda ()
    (if (== fairy_done 0)
        {
          (set! fairy_done 1)
          ;; 上游 DialoguesBean(24)：说完把仙子从 (行8,列5) 挪到 (行8,列4)，
          ;; 给玩家让开向上的通道（否则一楼的出口被仙子堵死）
          (if (and (== floor 0) (== (tile_get 8 5) 24))
              {
                (tile_set 8 5 0)
                (tile_set 8 4 24)
              }
              #f)
          (set! ykey (+ ykey 1))
          (set! bkey (+ bkey 1))
          (set! rkey (+ rkey 1))
          (set! d_pan 1)
          (open_text "仙子" TXT_FAIRY1)
        }
        (if (and (== it_cross 1) (== fairy_power 0))
            {
              (set! fairy_power 1)
              (set! hp (Math.floor (* hp (/ 4.0 3.0))))
              (set! atk (Math.floor (* atk (/ 4.0 3.0))))
              (set! def (Math.floor (* def (/ 4.0 3.0))))
              (set! d_pan 1)
              (open_text "仙子" TXT_FAIRY2)
            }
            (open_text "仙子" TXT_FAIRY3)))))

(define npc_talk
  (lambda (id r c)
    {
      (define sid (npc_shop id))
      (cond
        ((and (== floor 2) (== id 26))
         {
           (take_tile r c)
           (set! atk (+ atk 30))
           (set! d_pan 1)
           (open_text "神秘老人" "您已经得救了！\n哦，我的孩子，真是太感谢你了！\n这是我年轻时用过的钢剑，拿着它去解救公主吧！\n攻击力 +30。")
         })
        ((and (== floor 2) (== id 27))
         {
           (take_tile r c)
           (set! def (+ def 30))
           (set! d_pan 1)
           (open_text "商人" "您已经得救了！\n我是个商人，不知为什么被抓到这里来了。\n这面钢盾本来准备卖钱，现在就送给你吧！\n防御力 +30。")
         })
        ((< sid 0)
         ;; 这一层的老人/商人没有对应商店：照上游做法清掉图块并走上去（不会堵路）
         {
           (take_tile r c)
           (say "他摇了摇头，什么也没说")
         })
        ((== sid 6)
         (cond
           ((== sword15 1) (open_text "神秘老人" "剑已经给你了，年轻人。"))
           ((>= exp 500)
            { (set! exp (- exp 500)) (set! atk (+ atk 120)) (set! sword15 1)
              (set! d_pan 1)
              (open_text "神秘老人" "这把圣光剑就给你了！\n攻击力 +120。") })
           (else (open_text "神秘老人" "这把圣光剑可以加 120 点攻击，但要拿 500 点经验来换。你的经验还不够。"))))
        ((== sid 7)
         (cond
           ((== it_hammer 1) (open_text "神秘老人" "神榔已经在你手里了，快去吧。"))
           (else { (set! it_hammer 1) (set! d_pan 1)
                   (open_text "神秘老人" "我已经快封不住它了……\n把这个星光神榔带上，快去吧！") })))
        ((== sid 8)
         (cond
           ((== shield15 1) (open_text "商人" "货已经出手了。"))
           ((>= money 500)
            { (set! money (- money 500)) (set! def (+ def 120)) (set! shield15 1)
              (set! d_pan 1)
              (open_text "商人" "成交！星光盾归你了，\n防御力 +120。") })
           (else (open_text "商人" "这是我这儿最好的盾，防御 +120，只要 500 金币。你钱不够。"))))
        (else (shop_open sid)))
    }))

(define princess_talk
  (lambda ()
    (if (== won 0)
        (if (boss21_done)
            {
              (set! won 1)
              (open_text "公主" (String.concat TXT_PRINCESS (String.concat "\n\n" (fmt_stats))))
              (set! m_act 9)
            }
            (open_text "公主" "啊，你是来救我的吗？\n我还不能就这样出去——我要看着那个大恶魔被杀死！\n他就在第21层，变身后的攻击和防御都会提升很多。\n请你先杀死冥灵魔王，再回来接我！"))
        (open_text "公主" "快带我出去吧！"))))

;; ============================================================================
;; 模态框
;; ============================================================================

;; 战绩（通关/结局面板用）
(define fmt_stats
  (lambda ()
    {
      (define s "等级 ")
      (set! s (String.concat s (String.atom_to_string level)))
      (set! s (String.concat s " · 生命 "))
      (set! s (String.concat s (String.atom_to_string hp)))
      (set! s (String.concat s " · 用时 "))
      (set! s (String.concat s time_str))
      (set! s (String.concat s "\n攻击 "))
      (set! s (String.concat s (String.atom_to_string atk)))
      (set! s (String.concat s " · 防御 "))
      (set! s (String.concat s (String.atom_to_string def)))
      (set! s (String.concat s "\n金币 "))
      (set! s (String.concat s (String.atom_to_string money)))
      (set! s (String.concat s " · 经验 "))
      (set! s (String.concat s (String.atom_to_string exp)))
      s
    }))

(define close_modal
  (lambda ()
    {
      (set! mkind 0)
      (display "MTMODAL kind=0") (newline)
      (set! d_map 1)
      (set! d_pan 1)
      (set! d_str 1)
    }))

;; 打开文本页（pg = 一页行数）
(define open_text_n
  (lambda (title body pg)
    {
      (set! mkind 1)
      (set! m_title title)
      (set! m_lines (wrap_text body MDWRAP))
      (set! m_page 0)
      (set! m_pg (mini pg MDPG))       ; 不小于版面算出的每页行数（小屏+大字号）
      (set! m_act 0)
      (display "MTMODAL kind=1 title=") (display title) (newline)
      (set! m_pages (Math.ceil (/ (length m_lines) m_pg)))
      (if (<= m_pages 0) (set! m_pages 1) #f)
      (set! d_mdl 1)
    }))

(define open_text
  (lambda (title body)
    (open_text_n title body MDPG)))

(define text_next
  (lambda ()
    {
      (set! m_page (+ m_page 1))
      (if (>= m_page m_pages)
          (if (== m_act 9)
              (open_menu "通关！" '("重新开始" "继续逛逛") '(0 1) 3)
              (close_modal))
          (set! d_mdl 1))
    }))

(define open_menu
  (lambda (title rows data act)
    {
      (set! mkind 2)
      (set! m_title title)
      (set! m_rows rows)
      (set! m_data data)
      (set! m_act act)
      (set! m_sel 0)
      (set! d_mdl 1)
      (display "MTMODAL kind=2 title=") (display title) (newline)
    }))

(define menu_move
  (lambda (d)
    {
      (set! m_sel (+ m_sel d))
      (if (< m_sel 0) (set! m_sel 0) #f)
      (if (>= m_sel (length m_rows)) (set! m_sel (- (length m_rows) 1)) #f)
      (set! d_mdl 1)
    }))

(define menu_confirm
  (lambda ()
    (cond
      ((== m_act 1) (do_jump (get_item m_data m_sel)))
      ((== m_act 2) (shop_buy m_sel))
      ((== m_act 3)
       (if (== m_sel 1)
           (close_modal)
           (newgame)))
      ((== m_act 4)
       (if (== m_sel 0)
           (start_load_picker)
           { (close_modal) (say "新游戏：祝你好运") }))
      (else (close_modal)))))

;; ---- 商店 ----

(define shop_open
  (lambda (sid)
    {
      (set! shop_id sid)
      (open_menu (get_item SHOP_TITLES sid) (get_item SHOP_ROWS sid) '(0 1 2 3) 2)
      (display "MTSHOP sid=") (display sid) (newline)
    }))

;; 花钱/经验：够则扣掉并返回 #t
(define spend_money
  (lambda (cost)
    (if (>= money cost)
        {
          (set! money (- money cost))
          (set! d_pan 1)
          #t
        }
        #f)))

(define spend_exp
  (lambda (cost)
    (if (>= exp cost)
        {
          (set! exp (- exp cost))
          (set! d_pan 1)
          #t
        }
        #f)))

(define shop_buy
  (lambda (i)
    (cond
      ;; 离开（每个商店的第 4 项）
      ((== i 3) (close_modal))
      ((== shop_id 0)
       (cond
         ((== i 0) (if (spend_money 25) { (set! hp (+ hp 800)) (set! d_pan 1) (say "生命 +800") } (say "金币不足")))
         ((== i 1) (if (spend_money 25) { (set! atk (+ atk 4)) (set! d_pan 1) (say "攻击 +4") } (say "金币不足")))
         (else (if (spend_money 25) { (set! def (+ def 4)) (set! d_pan 1) (say "防御 +4") } (say "金币不足")))))
      ((== shop_id 3)
       (cond
         ((== i 0) (if (spend_money 100) { (set! hp (+ hp 4000)) (set! d_pan 1) (say "生命 +4000") } (say "金币不足")))
         ((== i 1) (if (spend_money 100) { (set! atk (+ atk 20)) (set! d_pan 1) (say "攻击 +20") } (say "金币不足")))
         (else (if (spend_money 100) { (set! def (+ def 20)) (set! d_pan 1) (say "防御 +20") } (say "金币不足")))))
      ((== shop_id 1)
       (cond
         ((== i 0) (if (spend_exp 100)
                       { (set! level (+ level 1)) (set! hp (+ hp 1000))
                         (set! atk (+ atk 7)) (set! def (+ def 7)) (set! d_pan 1)
                         (say "等级 +1，生命 +1000，攻防 +7") }
                       (say "经验不足")))
         ((== i 1) (if (spend_exp 30) { (set! atk (+ atk 5)) (set! d_pan 1) (say "攻击 +5") } (say "经验不足")))
         (else (if (spend_exp 30) { (set! def (+ def 5)) (set! d_pan 1) (say "防御 +5") } (say "经验不足")))))
      ((== shop_id 5)
       (cond
         ((== i 0) (if (spend_exp 270)
                       { (set! level (+ level 3)) (set! hp (+ hp 3000))
                         (set! atk (+ atk 21)) (set! def (+ def 21)) (set! d_pan 1)
                         (say "等级 +3，生命 +3000，攻防 +21") }
                       (say "经验不足")))
         ((== i 1) (if (spend_exp 95) { (set! atk (+ atk 17)) (set! d_pan 1) (say "攻击 +17") } (say "经验不足")))
         (else (if (spend_exp 95) { (set! def (+ def 17)) (set! d_pan 1) (say "防御 +17") } (say "经验不足")))))
      ((== shop_id 2)
       (cond
         ((== i 0) (if (spend_money 10) { (set! ykey (+ ykey 1)) (set! d_pan 1) (say "买了一把黄钥匙") } (say "金币不足")))
         ((== i 1) (if (spend_money 50) { (set! bkey (+ bkey 1)) (set! d_pan 1) (say "买了一把蓝钥匙") } (say "金币不足")))
         (else (if (spend_money 100) { (set! rkey (+ rkey 1)) (set! d_pan 1) (say "买了一把红钥匙") } (say "金币不足")))))
      ((== shop_id 4)
       (cond
         ((== i 0) (if (> ykey 0) { (set! ykey (- ykey 1)) (set! money (+ money 7)) (set! d_pan 1) (say "卖出黄钥匙，金币 +7") } (say "没有黄钥匙")))
         ((== i 1) (if (> bkey 0) { (set! bkey (- bkey 1)) (set! money (+ money 35)) (set! d_pan 1) (say "卖出蓝钥匙，金币 +35") } (say "没有蓝钥匙")))
         (else (if (> rkey 0) { (set! rkey (- rkey 1)) (set! money (+ money 70)) (set! d_pan 1) (say "卖出红钥匙，金币 +70") } (say "没有红钥匙")))))
      (else (say "")))
    (set! d_mdl 1)))

;; ---- 预测（L 键 / 面板按钮）----

;; 一只怪物的预测文本（多行）；分步拼接，避免深层嵌套的 String.concat
(define fmt_mon
  (lambda (id)
    {
      (define m (monster_of id))
      (define s "")
      (define d (forecast id))
      (set! s (String.concat (get_item m 5) "\n"))
      (set! s (String.concat s (String.concat "生命 " (String.concat (String.atom_to_string (get_item m 0)) "\n"))))
      (set! s (String.concat s (String.concat "攻击 " (String.concat (String.atom_to_string (get_item m 1)) "\n"))))
      (set! s (String.concat s (String.concat "防御 " (String.concat (String.atom_to_string (get_item m 2)) "\n"))))
      (set! s (String.concat s (String.concat "金币 " (String.concat (String.atom_to_string (get_item m 3)) "\n"))))
      (set! s (String.concat s (String.concat "经验 " (String.concat (String.atom_to_string (get_item m 4)) "\n"))))
      (set! s (String.concat s "损失 "))
      (if d
          (set! s (String.concat s (String.atom_to_string d)))
          (set! s (String.concat s "打不过")))
      (set! s (String.concat s "\n"))
      s
    }))

(define try_forecast
  (lambda ()
    (if (== it_forecast 0)
        (say "需要圣光徽才能预测")
        {
          (define i 0)
          (define id 0)
          (define txt "")
          (define seen (Table.make))
          (set! txt "")
          (while (< i 121)
            {
              (set! id (get_item lv (+ (* floor 121) i)))
              (if (and (is_monster id) (not (Table.contains seen id)))
                  {
                    (Table.set seen id 1)
                    (set! txt (String.concat txt (fmt_mon id)))
                  }
                  #f)
              (set! i (+ i 1))
            })
          (if (String.equals txt "") (say "本层没有怪物") (open_text_n "预测" txt 7))
        })))

;; ---- 跳跃（J 键 / 面板按钮）----

(define try_jump
  (lambda ()
    (if (== it_jump 0)
        (say "需要风之罗盘才能跳跃")
        {
          (set! mkind 4)
          (display "MTMODAL kind=4 title=楼层跳跃") (newline)
          (set! m_title "楼层跳跃")
          (set! m_sel floor)
          (set! d_mdl 1)
        })))

;; 跳跃网格几何（7 列 x 4 行；JGX/JGY/JGW/JGH 由 (layout_init) 现算，见「布局与常量」）
(define jump_cell_floor
  (lambda (px py)
    {
      (define c (Math.floor (/ (- px JGX) JGW)))
      (define r (Math.floor (/ (- py JGY) JGH)))
      (define f (+ (* r JGCOL) c))
      (if (and (>= f 0) (<= f maxfloor) (< f N_FLOORS) (< c JGCOL) (>= r 0))
          f
          (- 0 1))
    }))

;; 跳跃面板里的光标移动（按到过的楼层范围夹住）
(define jump_cursor
  (lambda (d)
    {
      (set! m_sel (+ m_sel d))
      (if (< m_sel 0) (set! m_sel 0) #f)
      (if (> m_sel maxfloor) (set! m_sel maxfloor) #f)
      (set! d_mdl 1)
    }))

(define do_jump
  (lambda (nf)
    {
      (set! floor nf)
      (cancel_walk)
      (place_on_floor nf)
      (close_modal)
      (set! d_pan 1)
      (display "MTFLOOR floor=") (display floor) (newline)
      (say (String.concat "跳跃到第 " (String.concat (String.atom_to_string floor) " 层")))
      (story_floor)
    }))

;; ---- 结局 ----

(define open_dead
  (lambda ()
    {
      (set! d_pan 1)
      (open_menu "你倒下了" '("重新开始") '(0) 3)
    }))

;; ============================================================================
;; 存档：保存进度 / 启动时询问 / 用文件选择器载入
;; ============================================================================
;;
;; 文件格式（纯文本，全部空白分隔，便于用 (String.parseNumber) 逐个读回）：
;;     MT2 <楼层 行 列 等级 生命 攻击 防御 金币 经验 黄蓝红钥匙
;;         十字架 圣光徽 罗盘 神榔 仙子已完成 仙子已加护 圣光剑 星光盾 通关
;;         到过的最高层 已过秒数 变更条数>
;;     <格子下标> <新图块 id>        × 变更条数
;;
;; 为什么只存"与原始关卡不同的格子"：开门、拾取、击杀在图块层面都表现为"某格从 X
;; 变成 0"，一局下来通常只有几十到几百处差异，存档因此只有几百字节到几 KB，
;; 不必把 27×121 个数字整体倾倒（那要多造十几 KB 短字符串，也更容易写错）。
;;
;; 文件名 save-YYYYMMDD-HHMM.mt：同一分钟内连续保存会覆盖同一份（不制造垃圾），
;; 跨分钟自然形成多个快照，选择器里按名字升序排列即时间顺序。
;; UTC 时间戳用 (Time.utc_days)/(Time.utc_sod)：32 位宿主（wasm32）上
;; (System.timestamp) 的毫秒会被截断成 mod 2^27，还原不出日期（同 filemgr.scm）。

;; 原始关卡的某一格（直接读 MAPS，不额外复制一份 27×121 的表）
(define base_tile
  (lambda (i)
    {
      (define f (Math.floor (/ i 121)))
      (get_item (get_item MAPS f) (- i (* 121 f)))
    }))

;; 拼 "数值 + 空格"
(define scat
  (lambda (s v)
    (String.concat (String.concat s (String.atom_to_string (Math.floor v))) " ")))

;; UTC 时间戳 YYYYMMDD-HHMM（Howard Hinnant 的 days→y/m/d 整数算法）
(define stamp_now
  (lambda ()
    {
      (define z 0)
      (define era 0)
      (define doe 0)
      (define t1 0)
      (define t2 0)
      (define yoe 0)
      (define y 0)
      (define doy 0)
      (define mp 0)
      (define dd 0)
      (define mo 0)
      (define sod 0)
      (define hh 0)
      (define mi 0)
      (set! z (+ (Time.utc_days) 719468))
      (set! era (Math.floor (/ z 146097)))
      (set! doe (- z (* era 146097)))
      (set! t1 (- doe (Math.floor (/ doe 1460))))
      (set! t2 (+ t1 (Math.floor (/ doe 36524))))
      (set! t1 (- t2 (Math.floor (/ doe 146096))))
      (set! yoe (Math.floor (/ t1 365)))
      (set! y (+ yoe (* era 400)))
      (set! t1 (+ (* 365 yoe) (Math.floor (/ yoe 4))))
      (set! t2 (- t1 (Math.floor (/ yoe 100))))
      (set! doy (- doe t2))
      (set! mp (Math.floor (/ (+ (* 5 doy) 2) 153)))
      (set! dd (+ (- doy (Math.floor (/ (+ (* 153 mp) 2) 5))) 1))
      (set! mo (if (< mp 10) (+ mp 3) (- mp 9)))
      (if (<= mo 2) (set! y (+ y 1)) #f)
      (set! sod (Time.utc_sod))
      (set! hh (Math.floor (/ sod 3600)))
      (set! mi (Math.floor (/ (mod sod 3600) 60)))
      (String.concat (String.atom_to_string y)
        (String.concat (pad2 mo)
          (String.concat (pad2 dd)
            (String.concat "-" (String.concat (pad2 hh) (pad2 mi))))))
    }))

;; 按空白切词（空格/制表/换行/回车）
(define split_ws
  (lambda (s)
    {
      (define i 0)
      (define n (String.length s))
      (define cur "")
      (define out (newl))
      (define cp 0)
      (while (< i n)
        {
          (set! cp (String.charCodeAt i s))
          (if (or (or (== cp 32) (== cp 10)) (or (== cp 13) (== cp 9)))
              {
                (if (> (String.length cur) 0) (push out cur) #f)
                (set! cur "")
              }
              (set! cur (String.concat cur (String.charAt s i))))
          (set! i (+ i 1))
        })
      (if (> (String.length cur) 0) (push out cur) #f)
      out
    }))

;; 读一个数字 token（越界/解析失败 → 0），游标后移
(define rnum
  (lambda ()
    {
      (define v 0)
      (if (>= tk_i tk_n)
          #f
          {
            (set! v (String.parseNumber (get_item tk_toks tk_i)))
            (if (undefined? v) (set! v 0) #f)
          })
      (set! tk_i (+ tk_i 1))
      (Math.floor v)
    }))

;; 写存档（返回 (Fs.write) 的布尔）
(define save_write
  (lambda (path)
    {
      (define s "")
      (define i 0)
      (define n 0)
      (define v 0)
      (set! s "MT2 ")
      (set! s (scat s floor))
      (set! s (scat s prow))
      (set! s (scat s pcol))
      (set! s (scat s level))
      (set! s (scat s hp))
      (set! s (scat s atk))
      (set! s (scat s def))
      (set! s (scat s money))
      (set! s (scat s exp))
      (set! s (scat s ykey))
      (set! s (scat s bkey))
      (set! s (scat s rkey))
      (set! s (scat s it_cross))
      (set! s (scat s it_forecast))
      (set! s (scat s it_jump))
      (set! s (scat s it_hammer))
      (set! s (scat s fairy_done))
      (set! s (scat s fairy_power))
      (set! s (scat s sword15))
      (set! s (scat s shield15))
      (set! s (scat s won))
      (set! s (scat s maxfloor))
      (set! s (scat s (Math.floor (/ (- (System.timestamp) t0) 1000))))
      ;; 特殊模式不落盘：开关与增量只活在本次会话（见 toggle_cheat 的注释），
      ;; 否则"拉满后再保存"会把作弊状态带进以后的正常游戏。
      ;; 先数变更条数，再逐条写（头行要带这个数，载入时才知道后面有几对）
      (set! i 0)
      (set! n 0)
      (while (< i (* N_FLOORS 121))
        {
          (if (not (== (get_item lv i) (base_tile i))) (set! n (+ n 1)) #f)
          (set! i (+ i 1))
        })
      (set! s (String.concat (scat s n) "\n"))
      (set! i 0)
      (while (< i (* N_FLOORS 121))
        {
          (set! v (get_item lv i))
          (if (not (== v (base_tile i)))
              {
                (set! s (scat s i))
                (set! s (String.concat s (String.concat (String.atom_to_string v) "\n")))
              }
              #f)
          (set! i (+ i 1))
        })
      (Fs.write path s)
    }))

;; 「特殊」按钮：开启 → 拉满攻击/防御/金币；再点 → 撤销增量、恢复原值
(define toggle_cheat
  (lambda ()
    {
      (if (== cheat_on 0)
          {
            (set! cheat_da (if (< atk CHEAT_ATK) (- CHEAT_ATK atk) 0))
            (set! cheat_dd (if (< def CHEAT_DEF) (- CHEAT_DEF def) 0))
            (set! cheat_dm (if (< money CHEAT_MONEY) (- CHEAT_MONEY money) 0))
            (set! cheat_dy (if (< ykey CHEAT_KEY) (- CHEAT_KEY ykey) 0))
            (set! cheat_db (if (< bkey CHEAT_KEY) (- CHEAT_KEY bkey) 0))
            (set! cheat_dr (if (< rkey CHEAT_KEY) (- CHEAT_KEY rkey) 0))
            (set! atk (+ atk cheat_da))
            (set! def (+ def cheat_dd))
            (set! money (+ money cheat_dm))
            (set! ykey (+ ykey cheat_dy))
            (set! bkey (+ bkey cheat_db))
            (set! rkey (+ rkey cheat_dr))
            (set! cheat_on 1)
            (say "特殊模式已开启：攻防与金币已拉满")
          }
          {
            ;; 只把"当前值"扣回增量（若期间被消耗过，扣完可能为负，夹到 0）
            (set! atk (- atk cheat_da))
            (if (< atk 0) (set! atk 0) #f)
            (set! def (- def cheat_dd))
            (if (< def 0) (set! def 0) #f)
            (set! money (- money cheat_dm))
            (if (< money 0) (set! money 0) #f)
            (set! ykey (- ykey cheat_dy))
            (if (< ykey 0) (set! ykey 0) #f)
            (set! bkey (- bkey cheat_db))
            (if (< bkey 0) (set! bkey 0) #f)
            (set! rkey (- rkey cheat_dr))
            (if (< rkey 0) (set! rkey 0) #f)
            (set! cheat_on 0)
            (set! cheat_da 0)
            (set! cheat_dd 0)
            (set! cheat_dm 0)
            (set! cheat_dy 0)
            (set! cheat_db 0)
            (set! cheat_dr 0)
            (say "特殊模式已关闭：已恢复开启前的数值")
          })
      (set! d_pan 1)
      (display "MTCHEAT on=") (display cheat_on)
      (display " atk=") (display atk)
      (display " def=") (display def)
      (display " money=") (display money) (newline)
    }))

;; 「保存」按钮：写一份带时间戳的存档
(define do_save
  (lambda ()
    {
      (define path "")
      (Fs.mkdir SAVE_DIR)
      (set! path (FSX.join SAVE_DIR
                   (String.concat "save-" (String.concat (stamp_now) ".mt"))))
      (if (save_write path)
          {
            (display "MTSAVE path=") (display path) (newline)
            (say (String.concat "已保存 " path))
          }
          {
            (display "MTSAVE fail") (newline)
            (say "保存失败（写入被拒绝）")
          })
    }))

;; 存档目录里是否已经有 .mt 存档（目录不存在/打不开 → #f）
(define saves_any
  (lambda ()
    {
      (define ls '())
      (define i 0)
      (define k 0)
      (set! ls (Fs.list SAVE_DIR))
      (if (list? ls)
          {
            (set! i 0)
            (while (< i (length ls))
              {
                ;; FSX.ext_of 返回**带点**的扩展名（".mt"）；SAVE_EXT 是不带点的过滤串
                (if (String.equals (FSX.ext_of (get_item ls i)) ".mt") (set! k 1) #f)
                (set! i (+ i 1))
              })
          }
          #f)
      k
    }))

;; 载入选中的存档；损坏/版本不符时保留当前（新）局面并提示
(define save_load
  (lambda (path)
    {
      (define txt (Fs.read path))
      (define toks '())
      (define nf 0)
      (define nr 0)
      (define nc 0)
      (define lv2 0)
      (define hp2 0)
      (define atk2 0)
      (define def2 0)
      (define mo2 0)
      (define ex2 0)
      (define yk2 0)
      (define bk2 0)
      (define rk2 0)
      (define c1 0)
      (define c2 0)
      (define c3 0)
      (define c4 0)
      (define f1 0)
      (define f2 0)
      (define f3 0)
      (define f4 0)
      (define wn2 0)
      (define mf2 0)
      (define el2 0)
      (define nch 0)
      (define ok 0)
      (define i 0)
      (if (null? txt)
          (say "读不到存档文件")
          {
            (set! toks (split_ws txt))
            (set! tk_toks toks)
            (set! tk_n (length toks))
            (set! tk_i 1)
            ;; MT2 头行 = 1 个版本号 + 24 个数值字段；至少 25 个 token（0 条图块差异也合法）
            (if (and (>= tk_n 25) (String.equals (get_item toks 0) "MT2"))
                {
                  (set! nf (rnum))
                  (set! nr (rnum))
                  (set! nc (rnum))
                  (set! lv2 (rnum))
                  (set! hp2 (rnum))
                  (set! atk2 (rnum))
                  (set! def2 (rnum))
                  (set! mo2 (rnum))
                  (set! ex2 (rnum))
                  (set! yk2 (rnum))
                  (set! bk2 (rnum))
                  (set! rk2 (rnum))
                  (set! c1 (rnum))
                  (set! c2 (rnum))
                  (set! c3 (rnum))
                  (set! c4 (rnum))
                  (set! f1 (rnum))
                  (set! f2 (rnum))
                  (set! f3 (rnum))
                  (set! f4 (rnum))
                  (set! wn2 (rnum))
                  (set! mf2 (rnum))
                  (set! el2 (rnum))
                  (set! nch (rnum))
                  (set! ok 1)
                }
                #f)
            ;; 基本自洽性检查：越界就当成损坏（宁可让玩家继续新局，也不要把坏数据写进状态）
            (if (== ok 1)
                (if (or (or (< nf 0) (>= nf N_FLOORS))
                        (or (or (< nr 0) (>= nr 11)) (or (< nc 0) (>= nc 11))))
                    (set! ok 0)
                    #f)
                #f)
            (if (and (== ok 1) (<= hp2 0)) (set! ok 0) #f)
            (if (== ok 0)
                {
                  (display "MTLOAD bad ") (display path) (newline)
                  (say "存档损坏或版本不符，继续新游戏")
                }
                {
                  (set! floor nf)
                  (set! prow nr)
                  (set! pcol nc)
                  (set! level (if (< lv2 1) 1 lv2))
                  (set! hp hp2)
                  (set! atk atk2)
                  (set! def def2)
                  (set! money mo2)
                  (set! exp ex2)
                  (set! ykey yk2)
                  (set! bkey bk2)
                  (set! rkey rk2)
                  (set! it_cross c1)
                  (set! it_forecast c2)
                  (set! it_jump c3)
                  (set! it_hammer c4)
                  (set! fairy_done f1)
                  (set! fairy_power f2)
                  (set! sword15 f3)
                  (set! shield15 f4)
                  (set! won wn2)
                  (set! maxfloor (if (> mf2 nf) mf2 nf))
                  (set! cheat_on 0)
                  (set! cheat_da 0)
                  (set! cheat_dd 0)
                  (set! cheat_dm 0)
                  (set! cheat_dy 0)
                  (set! cheat_db 0)
                  (set! cheat_dr 0)
                  ;; 关卡差异
                  (set! i 0)
                  (while (< i nch)
                    {
                      (set! c1 (rnum))
                      (set! c2 (rnum))
                      (if (and (>= c1 0) (< c1 (* N_FLOORS 121)))
                          (set_item! lv c1 c2)
                          #f)
                      (set! i (+ i 1))
                    })
                  (set! mkind 0)
                  (set! walk_path (newl))
                  (set! frame 0)
                  (set! toast "")
                  (set! toast_until 0)
                  (set! t0 (- (System.timestamp) (* el2 1000)))
                  (set! last_sec -1)
                  (set! anim_at (+ (System.timestamp) ANIM_MS))
                  (set! d_map 1)
                  (set! d_pan 1)
                  (set! d_str 1)
                  (set! d_mdl 1)
                  (display "MTLOAD ok path=") (display path)
                  (display " floor=") (display floor)
                  (display " hp=") (display hp) (newline)
                  (say (String.concat "已载入存档：第" (String.concat (String.atom_to_string floor) "层")))
                  (story_floor)
                })
          })
    }))

;; 打开文件选择器挑存档（选择器自己画整屏、自己处理输入，期间节拍提到 60Hz）
(define start_load_picker
  (lambda ()
    {
      (set! mkind 0)
      (set! d_mdl 0)
      (set! fp_on 1)
      (FP.start_at "选择存档" SAVE_EXT SAVE_DIR)   ; 直接从存档目录开始浏览
      (set_tick FAST_TICK_MS)
      (display "MTLOAD picker") (newline)
    }))

;; 选择器每拍：0 进行中 / 1 已选中 / 2 已取消
(define fp_tick
  (lambda ()
    {
      (define r (FP.step))
      (define path "")
      (if (== r 1)
          {
            (set! path (FP.result))
            (FP.reset)
            (set! fp_on 0)
            (set_tick TICK_MS)
            (save_load path)
            (redraw_all)
          }
          (if (== r 2)
              {
                (FP.reset)
                (set! fp_on 0)
                (set_tick TICK_MS)
                ;; 取消（右上角「取消」或硬 A/ESC）：回到"发现存档"的询问
                (redraw_all)
                (open_menu "发现存档" '("继续游戏（选择存档）" "新游戏") '(0 1) 4)
              }
              #f))
      #t }))

;; ============================================================================
;; 寻路：点地图任意格子 → 找一条路线、画出路线、自动走过去
;; ============================================================================
;;
;; 需求约束（关键）：**自动行走必须先在任何会触发动作的格子之前停下**——门（会耗钥匙）、
;; 道具（拾取）、怪物（开战）、NPC（对话）、商店、楼梯（换层）一律不进路径。路径只由
;; "踩上去什么都不发生"的格子组成，所以自动走完也不会误触发任何交互；拾取/打怪/开门
;; 仍要玩家自己再点一下（点相邻格 = 立刻交互，这条老路径不变）。
;;
;; 目标本身不可走时（点了道具/怪物/NPC/门）：走到它**距离最近的可达邻居**就停，
;; 于是玩家接着点那个目标格即可完成交互。
;;
;; 算法：11x11 网格上的 BFS（四邻），距离/父指针各 121 个槽；路线从目标回溯再反转。
;; 每 100ms 走一格；任何手动输入（方向键、按下屏幕）、模态框打开、楼层变化、
;; 或某一格走不动（被事件打断）都会立刻作废整条路线。

;; 允许自动通行的图块：地面 0、可过墙别名 119/129、可过的护栏 115（踩上去只是变成地面，
;; 不产生任何交互）。其余一律不进路径。
(define WALK_MS 100)      ; 自动行走每格间隔（ms）

(define walkable_id
  (lambda (id)
    (or (or (== id 0) (== id 119)) (or (== id 129) (== id 115)))))

(define pf_dist '())      ; 121 个距离（-1 = 未访问）
(define pf_par '())       ; 121 个父格子下标
(define pf_queue '())     ; BFS 队列
(define pf_qh 0)          ; 队头游标

(define walk_path '())    ; 待走的格子下标表（空表 = 没有自动行走）
(define walk_at 0)        ; 下一格的时刻（ms）

(define pf_reset
  (lambda ()
    {
      (define i 0)
      (set! pf_dist (newl))
      (set! pf_par (newl))
      (set! pf_queue (newl))
      (set! pf_qh 0)
      (set! i 0)
      (while (< i 121)
        {
          (push pf_dist (- 0 1))
          (push pf_par (- 0 1))
          (set! i (+ i 1))
        })
    }))

;; 尝试把一个邻格入队（未访问 + 可自动通行）
(define pf_visit
  (lambda (cell from d)
    {
      (define r 0)
      (define c 0)
      (if (and (>= cell 0) (< cell 121) (== (get_item pf_dist cell) (- 0 1)))
          {
            (set! r (Math.floor (/ cell 11)))
            (set! c (- cell (* 11 r)))
            (if (walkable_id (tile_get r c))
                {
                  (set_item! pf_dist cell d)
                  (set_item! pf_par cell from)
                  (push pf_queue cell)
                }
                #f)
          }
          #f)
    }))

;; 从玩家所在格做一次 BFS
(define pf_search
  (lambda ()
    {
      (define from 0)
      (define d 0)
      (define r 0)
      (define c 0)
      (define start (+ (* prow 11) pcol))
      (pf_reset)
      (set_item! pf_dist start 0)
      (push pf_queue start)
      (while (< pf_qh (length pf_queue))
        {
          (set! from (get_item pf_queue pf_qh))
          (set! d (+ (get_item pf_dist from) 1))
          (set! r (Math.floor (/ from 11)))
          (set! c (- from (* 11 r)))
          (if (> r 0) (pf_visit (- from 11) from d) #f)
          (if (< r 10) (pf_visit (+ from 11) from d) #f)
          (if (> c 0) (pf_visit (- from 1) from d) #f)
          (if (< c 10) (pf_visit (+ from 1) from d) #f)
          (set! pf_qh (+ pf_qh 1))
        })
    }))

;; 从 BFS 结果回溯出 start→goal 的格子序列（不含起点）
(define pf_path_to
  (lambda (goal)
    {
      (define tmp (newl))
      (define out (newl))
      (define i 0)
      (define cell goal)
      (define start (+ (* prow 11) pcol))
      (while (and (not (== cell (- 0 1))) (not (== cell start)))
        {
          (push tmp cell)
          (set! cell (get_item pf_par cell))
        })
      (set! i (- (length tmp) 1))
      (while (>= i 0)
        {
          (push out (get_item tmp i))
          (set! i (- i 1))
        })
      out
    }))

;; 作废当前自动行走（手动输入 / 被打断时调用）
(define cancel_walk
  (lambda ()
    (if (> (length walk_path) 0)
        {
          (set! walk_path (newl))
          (set! d_map 1)
        }
        #f)))

(define start_walk
  (lambda (path)
    {
      (set! walk_path path)
      (set! walk_at (+ (System.timestamp) 60))
      (set! d_map 1)
      (if (== (length path) 0)
          (say "已经在目标旁边了，点目标格与它交互")
          {
            (display "MTWALK len=")
            (display (length path))
            (newline)
          })
    }))

;; 走到 (tr,tc)：可走则直达；不可走则走到它最近的可达邻居（停在交互之前）
(define goto_cell
  (lambda (tr tc)
    {
      (define goal (+ (* tr 11) tc))
      (define best (- 0 1))
      (define bestd 100000)
      (define d 0)
      (define cell 0)
      (define r 0)
      (define c 0)
      (pf_search)
      (if (> (get_item pf_dist goal) (- 0 1))
          (set! best goal)
          {
            ;; 目标本身不可走：在它的四个邻格里挑 BFS 距离最近的那个
            (set! cell (- goal 11))
            (if (and (>= tr 1) (> (get_item pf_dist cell) (- 0 1)))
                (if (< (get_item pf_dist cell) bestd)
                    {
                      (set! bestd (get_item pf_dist cell))
                      (set! best cell)
                    }
                    #f)
                #f)
            (set! cell (+ goal 11))
            (if (and (< tr 10) (> (get_item pf_dist cell) (- 0 1)))
                (if (< (get_item pf_dist cell) bestd)
                    {
                      (set! bestd (get_item pf_dist cell))
                      (set! best cell)
                    }
                    #f)
                #f)
            (set! cell (- goal 1))
            (if (and (>= tc 1) (> (get_item pf_dist cell) (- 0 1)))
                (if (< (get_item pf_dist cell) bestd)
                    {
                      (set! bestd (get_item pf_dist cell))
                      (set! best cell)
                    }
                    #f)
                #f)
            (set! cell (+ goal 1))
            (if (and (< tc 10) (> (get_item pf_dist cell) (- 0 1)))
                (if (< (get_item pf_dist cell) bestd)
                    {
                      (set! bestd (get_item pf_dist cell))
                      (set! best cell)
                    }
                    #f)
                #f)
          })
      (if (== best (- 0 1))
          (say "没有可走的路（门/道具/怪物会挡路，先去处理它们）")
          (start_walk (pf_path_to best)))
    }))

;; 每拍推进一格；走不动（被事件打断）或出现模态框就作废
(define walk_tick
  (lambda ()
    {
      (define cell 0)
      (define r 0)
      (define c 0)
      (define pr 0)
      (define pc 0)
      (if (and (> (length walk_path) 0) (>= (System.timestamp) walk_at))
          (if (not (== mkind 0))
              (cancel_walk)
              {
                (set! cell (get_item walk_path 0))
                (set! walk_path (cdr walk_path))
                (set! r (Math.floor (/ cell 11)))
                (set! c (- cell (* 11 r)))
                (set! pr prow)
                (set! pc pcol)
                (try_step (- r prow) (- c pcol))
                (if (and (== prow pr) (== pcol pc))
                    {
                      ;; 这一格没能走进去（被挡住或触发了别的动作）→ 停下
                      (set! walk_path (newl))
                      (set! d_map 1)
                    }
                    #f)
                (set! walk_at (+ (System.timestamp) WALK_MS))
                (set! d_map 1)
              })
          #f)
    }))

;; 在地图上画路线（每个待走格一个亮点，终点描一个方框）
(define draw_walk_path
  (lambda ()
    {
      (define i 0)
      (define n (length walk_path))
      (define cell 0)
      (define r 0)
      (define c 0)
      (while (< i n)
        {
          (set! cell (get_item walk_path i))
          (set! r (Math.floor (/ cell 11)))
          (set! c (- cell (* 11 r)))
          (Gfx.fill_dot_aa_mode (+ (+ MX (* c TILE)) (Math.floor (/ TILE 2.0)))
                                (+ (+ MY (* r TILE)) (Math.floor (/ TILE 2.0)))
                                (* 0.11 TILE) 110 200 255 1)
          (if (== i (- n 1))
              (Gfx.draw_rect (+ MX (* c TILE)) (+ MY (* r TILE)) TILE TILE 110 200 255)
              #f)
          (set! i (+ i 1))
        })
    }))

;; ============================================================================
;; 绘制
;; ============================================================================

(define draw_btn
  (lambda (x y w h label on)
    {
      (if (== on 1)
          (Gfx.fill_rect x y w h C_BTN_R C_BTN_G C_BTN_B)
          (Gfx.fill_rect x y w h C_BOFF_R C_BOFF_G C_BOFF_B))
      (Gfx.draw_rect x y w h C_LINE_R C_LINE_G C_LINE_B)
      (draw_text_clip label (+ x (u 3)) (vcen y h) (- w (* 2 (u 3))) 226 232 242)
    }))

;; 地图：11x11 图块 + 玩家精灵 + 长消息浮条
(define draw_map
  (lambda ()
    {
      ;; 左栏底色（地图居中后四周的留白）。**只画到消息条顶**：消息条是单独的脏区，
      ;; 这里一并擦掉的话，“只置 d_map” 的那些拍（自动行走/换图块）会把消息擦没。
      (Gfx.fill_rect 0 0 LCOLW STRIPY C_PAGE_R C_PAGE_G C_PAGE_B)
      (set! rr 0)
      (while (< rr GRID)
        {
          (set! cc 0)
          (while (< cc GRID)
            {
              (set! tid (tile_get rr cc))
              (set! sx (+ MX (* cc TILE)))
              (set! sy (+ MY (* rr TILE)))
              (if (not (draw_tile tid sx sy TILE TILE))
                  {
                    ;; 贴图缺失兜底：墙深灰、其余深蓝
                    (if (== tid 1)
                        (Gfx.fill_rect sx sy TILE TILE 70 70 84)
                        (Gfx.fill_rect sx sy TILE TILE 30 34 48))
                  }
                  #f)
              (set! cc (+ cc 1))
            })
          (set! rr (+ rr 1))
        })
      (if (> (length walk_path) 0) (draw_walk_path) #f)
      ;; 玩家：贴图已在离线生成时就叠在地面贴图上（见 tools/gen_mtower_assets.py），
      ;; 因此和图块一样从玩家图集裁剪并缩放到整格——sprite 接口只能按原始 20px 尺寸画，
      ;; 无法跟随格边长缩放（大屏上会变成一个“小人站在大格子里”）。
      (draw_player facing (+ MX (* pcol TILE)) (+ MY (* prow TILE)) TILE TILE)
      (if (and (> toast_until 0) (< (System.timestamp) toast_until))
          (draw_toast)
          #f)
    }))

;; 长消息浮条：贴地图下沿，最多三行（行宽按实测折行）
(define draw_toast
  (lambda ()
    {
      (define lines (wrap_text toast TOASTWRAP))
      (define n (if (> (length lines) 3) 3 (length lines)))
      (define i 0)
      (define tx (+ MX (u 6)))
      (define tw (- MAPW (u 12)))
      (define th (+ (u 12) (* n ULH)))
      (define ty (- (+ MY MAPH) (+ (u 8) th)))
      (Gfx.rounded_rect tx ty tw th (u 6) (u 6) (u 6) (u 6) 10 12 20 110)
      (Gfx.draw_rect tx ty tw th C_GOLD_R C_GOLD_G C_GOLD_B)
      (while (< i n)
        {
          (Gfx.draw_text_px UF (get_item lines i) (+ tx (u 6)) (+ (+ ty (u 6)) (* i ULH))
                            C_VAL_R C_VAL_G C_VAL_B)
          (set! i (+ i 1))
        })
    }))

;; 面板里的一个特殊道具槽：有则画贴图，无则画暗槽
(define panel_item
  (lambda (icon_id x have)
    {
      (Gfx.fill_rect x SLOTY SLOTSZ SLOTSZ 26 29 38)
      (if (== have 1)
          (draw_tile icon_id x SLOTY SLOTSZ SLOTSZ)
          #f)
      (Gfx.draw_rect x SLOTY SLOTSZ SLOTSZ C_LINE_R C_LINE_G C_LINE_B)
    }))

;; 状态面板
(define draw_panel
  (lambda ()
    {
      (define vr 0)
      (define lx 0)
      (define kx 0)
      (define i 0)
      (set! vr (- SW (u 6)))          ; 数值右对齐的右缘
      (set! lx (+ PANX (u 4)))        ; 标签左缘
      (set! kx (+ PANX (u 6)))        ; 钥匙图标左缘
      (Gfx.fill_rect PANX 0 PANW SH C_PAN_R C_PAN_G C_PAN_B)
      (Gfx.fill_rect PANX 0 LW SH C_LINE_R C_LINE_G C_LINE_B)
      ;; 标题：右缘让开右上角的「退出」按钮（大字号下也不互压）
      (draw_text_clip (String.concat "第" (String.concat (String.atom_to_string floor) "层"))
                      lx TITLEY (- (- (EX.bx) (u 2)) lx)
                      C_GOLD_R C_GOLD_G C_GOLD_B)
      (Gfx.draw_text_px UF "等级" lx STATY C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r level vr STATY C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "生命" lx (+ STATY ROWSTEP) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r hp vr (+ STATY ROWSTEP) C_OK_R C_OK_G C_OK_B)
      (Gfx.draw_text_px UF "攻击" lx (+ STATY (* 2 ROWSTEP)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r atk vr (+ STATY (* 2 ROWSTEP)) C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "防御" lx (+ STATY (* 3 ROWSTEP)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r def vr (+ STATY (* 3 ROWSTEP)) C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "金币" lx (+ STATY (* 4 ROWSTEP)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r money vr (+ STATY (* 4 ROWSTEP)) C_GOLD_R C_GOLD_G C_GOLD_B)
      (Gfx.draw_text_px UF "经验" lx (+ STATY (* 5 ROWSTEP)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r exp vr (+ STATY (* 5 ROWSTEP)) C_VAL_R C_VAL_G C_VAL_B)
      ;; 三色钥匙：直接用小号贴图（图块 6/7/8）+ 数字，比色块好认
      (set! i 0)
      (while (< i 3)
        {
          (draw_tile (+ 6 i) kx
                     (+ (+ KEYY (* i KEYSTEP)) (Math.floor (/ (- ULH KICON) 2.0)))
                     KICON KICON)
          (set! i (+ i 1))
        })
      (draw_int_r ykey vr KEYY C_VAL_R C_VAL_G C_VAL_B)
      (draw_int_r bkey vr (+ KEYY KEYSTEP) C_VAL_R C_VAL_G C_VAL_B)
      (draw_int_r rkey vr (+ KEYY (* 2 KEYSTEP)) C_VAL_R C_VAL_G C_VAL_B)
      ;; 特殊道具（十字架 / 圣光徽 / 罗盘 / 神榔）：拿到的画贴图，没拿到的留空槽；
      ;; 极端字号下（SLOTSZ=0）整行省略，见 layout_calc 的降级说明
      (if (> SLOTSZ 4)
          {
            (panel_item 32 lx it_cross)
            (panel_item 34 (+ (+ lx SLOTSZ) (u 6)) it_forecast)
            (panel_item 35 (+ (+ lx (* 2 (+ SLOTSZ (u 6)))) 0) it_jump)
            (panel_item 38 (+ (+ lx (* 3 (+ SLOTSZ (u 6)))) 0) it_hammer)
          }
          #f)
      (if (== cheat_on 1)
          (Gfx.draw_text_px UF "特殊" lx BTNY1 C_GOLD_R C_GOLD_G C_GOLD_B)
          #f)

      (draw_btn (+ PANX (u 2)) BTNY0 BTNW BTNH "预测" it_forecast)
      (draw_btn (+ (+ (+ PANX (u 2)) BTNW) BTNGAP) BTNY0 BTNW BTNH "跳跃" it_jump)
      (draw_btn (+ PANX (u 2)) BTNY1 BTNW BTNH "帮助" 1)
      (draw_btn (+ (+ (+ PANX (u 2)) BTNW) BTNGAP) BTNY1 BTNW BTNH "保存" 1)
      ;; 特殊模式开关（第三行整行按钮；开启时按钮亮起来）
      (draw_btn (+ PANX (u 2)) BTNY2 BTNWF BTNH (if (== cheat_on 1) "特殊·开" "特殊·关")
                (if (== cheat_on 1) 1 0))
    }))

;; 底部消息条（左：消息；右：计时）
(define draw_strip
  (lambda ()
    {
      (Gfx.fill_rect 0 STRIPY MAPW STRIPH C_PAN_R C_PAN_G C_PAN_B)
      (Gfx.fill_rect 0 STRIPY MAPW LW C_LINE_R C_LINE_G C_LINE_B)
      (draw_text_clip msg (u 4) (vcen STRIPY STRIPH) MSGW C_LAB_R C_LAB_G C_LAB_B)
      (draw_text_r time_str (- MAPW (u 4)) (vcen STRIPY STRIPH) C_LAB_R C_LAB_G C_LAB_B)
    }))

;; 模态框外框
(define draw_mdl_frame
  (lambda ()
    {
      (Gfx.fill_rect MDX MDY MDW MDH C_MDL_R C_MDL_G C_MDL_B)
      (Gfx.draw_rect MDX MDY MDW MDH C_GOLD_R C_GOLD_G C_GOLD_B)
      (draw_text_clip m_title MDLX MDTY (- MDW (* 2 (u 10))) C_GOLD_R C_GOLD_G C_GOLD_B)
      (Gfx.fill_rect MDLX MDLY MDLW LW C_LINE_R C_LINE_G C_LINE_B)
    }))

;; 文本页（一页 MDPG 行）
(define draw_mdl_text
  (lambda ()
    {
      (define i 0)
      (define idx 0)
      (define n (length m_lines))
      (draw_mdl_frame)
      (while (and (< i m_pg) (< (+ (* m_page m_pg) i) n))
        {
          (set! idx (+ (* m_page m_pg) i))
          (Gfx.draw_text_px UF (get_item m_lines idx) MDTX (+ MDT0 (* i ULH))
                            C_VAL_R C_VAL_G C_VAL_B)
          (set! i (+ i 1))
        })
      (draw_text_r (String.concat (String.atom_to_string (+ m_page 1))
                    (String.concat "/" (String.atom_to_string m_pages)))
                    (- (+ MDX MDW) (u 10)) MDFOOT C_LAB_R C_LAB_G C_LAB_B)
      (Gfx.draw_text_px UF "点一下继续" MDTX MDFOOT C_LAB_R C_LAB_G C_LAB_B)
    }))

;; 菜单页（跳跃 / 商店 / 重开 / 存档询问）
(define draw_mdl_menu
  (lambda ()
    {
      (define i 0)
      (define y 0)
      (define mx 0)
      (define tx 0)
      (set! mx (+ MDX (u 6)))
      (set! tx (+ MDX (u 12)))
      (draw_mdl_frame)
      (while (< i (length m_rows))
        {
          (set! y (+ MDRY0 (* i MDRSTEP)))
          (if (== i m_sel)
              (Gfx.fill_rect mx y (- MDW (* 2 (u 6))) MDRH C_SEL_R C_SEL_G C_SEL_B)
              #f)
          (draw_text_clip (get_item m_rows i) tx (vcen y MDRH) (- MDW (* 2 (u 12)))
                          (if (== i m_sel) C_GOLD_R C_VAL_R)
                          (if (== i m_sel) C_GOLD_G C_VAL_G)
                          (if (== i m_sel) C_GOLD_B C_VAL_B))
          (set! i (+ i 1))
        })
      (if (== m_act 2)
          (draw_text_clip (String.concat "金币 " (String.concat (String.atom_to_string money)
                            (String.concat "   经验 " (String.atom_to_string exp))))
                          tx MDNOTE (- MDW (* 2 (u 12))) C_LAB_R C_LAB_G C_LAB_B)
          #f)
      (if (== m_act 1)
          (draw_text_clip "到过的楼层都能跳" tx MDNOTE (- MDW (* 2 (u 12)))
                          C_LAB_R C_LAB_G C_LAB_B)
          #f)
      (draw_text_clip "↑↓ 选 · 点行或回车确认" MDTX MDFOOT (- MDW (* 2 (u 10)))
                      C_LAB_R C_LAB_G C_LAB_B)
    }))

;; 跳跃网格（mkind 4）：每格一个楼层号，到过的层才可点
(define draw_mdl_jump
  (lambda ()
    {
      (define f 0)
      (define c 0)
      (define r 0)
      (define x 0)
      (define y 0)
      (define cw 0)
      (define ch 0)
      (define s "")
      (set! cw (- JGW (u 1)))
      (set! ch (- JGH (u 2)))
      (draw_mdl_frame)
      (set! f 0)
      (while (< f N_FLOORS)
        {
          (set! r (Math.floor (/ f JGCOL)))
          (set! c (- f (* r JGCOL)))
          (set! x (+ JGX (* c JGW)))
          (set! y (+ JGY (* r JGH)))
          (set! s (String.atom_to_string f))
          (if (<= f maxfloor)
              {
                (if (== f m_sel)
                    (Gfx.fill_rect x y cw ch C_SEL_R C_SEL_G C_SEL_B)
                    (Gfx.fill_rect x y cw ch 26 30 42))
                (Gfx.draw_rect x y cw ch C_LINE_R C_LINE_G C_LINE_B)
                (Gfx.draw_text_px UF s (+ x (Math.floor (/ (- cw (twp s)) 2.0))) (vcen y ch)
                                  (if (== f m_sel) C_GOLD_R C_VAL_R)
                                  (if (== f m_sel) C_GOLD_G C_VAL_G)
                                  (if (== f m_sel) C_GOLD_B C_VAL_B))
              }
              {
                (Gfx.fill_rect x y cw ch 20 22 30)
                (Gfx.draw_text_px UF s (+ x (Math.floor (/ (- cw (twp s)) 2.0))) (vcen y ch)
                                  70 74 88)
              })
          (set! f (+ f 1))
        })
      (draw_text_clip "点楼层 · ↑↓←→ 选 · 回车确认" MDTX MDFOOT (- MDW (* 2 (u 10)))
                      C_LAB_R C_LAB_G C_LAB_B)
    }))

;; 战斗画面
(define draw_mdl_battle
  (lambda ()
    {
      (define m (monster_of bm_id))
      (define w1 0)
      (define w2 0)
      (define vr 0)
      (set! vr (- (+ MDX MDW) (u 10)))
      (draw_mdl_frame)
      (draw_tile bm_id BIYX BIYY BICON BICON)
      (Gfx.draw_rect (- BIYX (u 1)) (- BIYY (u 1)) (+ BICON (* 2 (u 1))) (+ BICON (* 2 (u 1)))
                     C_LINE_R C_LINE_G C_LINE_B)
      (draw_text_clip bm_name BIX BIYY (- vr BIX) C_GOLD_R C_GOLD_G C_GOLD_B)
      (Gfx.draw_text_px UF "生命" BIX (+ BIYY BROWH) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r bm_hp vr (+ BIYY BROWH) C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "攻击" BIX (+ BIYY (* 2 BROWH)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r (get_item m 1) vr (+ BIYY (* 2 BROWH)) C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "防御" BIX (+ BIYY (* 3 BROWH)) C_LAB_R C_LAB_G C_LAB_B)
      (draw_int_r (get_item m 2) vr (+ BIYY (* 3 BROWH)) C_VAL_R C_VAL_G C_VAL_B)

      (Gfx.draw_text_px UF "怪物" BIYX BLAB1 C_LAB_R C_LAB_G C_LAB_B)
      (Gfx.fill_rect BIYX BBAR1 BBARW BBARH 30 24 26)
      (set! w1 (if (<= bm_hp 0) 0 (Math.floor (* BBARW (/ bm_hp bm_hp0)))))
      (Gfx.fill_rect BIYX BBAR1 w1 BBARH 216 96 96)
      (draw_int_r bm_hp vr BVAL1 C_VAL_R C_VAL_G C_VAL_B)
      (Gfx.draw_text_px UF "你" BIYX BLAB2 C_LAB_R C_LAB_G C_LAB_B)
      (Gfx.fill_rect BIYX BBAR2 BBARW BBARH 24 30 26)
      (set! w2 (if (<= bm_php 0) 0 (Math.floor (* BBARW (/ bm_php bm_php0)))))
      (Gfx.fill_rect BIYX BBAR2 w2 BBARH 120 212 140)
      (draw_int_r bm_php vr BVAL2 C_VAL_R C_VAL_G C_VAL_B)
      (draw_text_clip (String.concat "预测损失 " (if (forecast bm_id)
                                                   (String.atom_to_string (forecast bm_id))
                                                   "?"))
                      BIYX BFOOT (- MDW (* 2 (u 10))) C_LAB_R C_LAB_G C_LAB_B)
    }))

;; 一帧绘制（分块：只有对应脏标记置位时才重画该块）
(define render
  (lambda ()
    {
      (if (== d_map 1) (draw_map) #f)
      (if (== d_pan 1) (draw_panel) #f)
      (if (== d_str 1) (draw_strip) #f)
      (if (== d_mdl 1)
          (cond
            ((== mkind 1) (draw_mdl_text))
            ((== mkind 2) (draw_mdl_menu))
            ((== mkind 3) (draw_mdl_battle))
            ((== mkind 4) (draw_mdl_jump))
            (else #f))
          #f)
      (EX.draw_button)
      (Gfx.refresh)
      (set! d_map 0)
      (set! d_pan 0)
      (set! d_str 0)
      (set! d_mdl 0)
    }))

;; 需要整屏重画（退出确认框关掉之后补一次，擦掉对话框像素）
(define redraw_all
  (lambda ()
    {
      (set! d_map 1)
      (set! d_pan 1)
      (set! d_str 1)
      (set! d_mdl 1)
      (render)
    }))

;; ============================================================================
;; 输入
;; ============================================================================

(define tap_map
  (lambda (px py)
    {
      (define c (mini (maxi (Math.floor (/ (* 1.0 (- px MX)) (* 1.0 TILE))) 0) 10))
      (define r (mini (maxi (Math.floor (/ (* 1.0 (- py MY)) (* 1.0 TILE))) 0) 10))
      (define dr (- r prow))
      (define dc (- c pcol))
      (cond
        ((and (== dr 0) (== dc 0)) #f)
        ;; 相邻格：玩家亲自交互（拾取/开门/打怪/对话都走这条）
        ((and (<= (Math.abs dr) 1) (<= (Math.abs dc) 1))
         (if (> (Math.abs dr) (Math.abs dc))
             (try_step (if (> dr 0) 1 -1) 0)
             (try_step 0 (if (> dc 0) 1 -1))))
        ;; 远处：寻路 → 画路线 → 自动走（在道具/怪物/NPC/门之前停下）
        (else (goto_cell r c)))
    }))

(define tap_panel
  (lambda (px py)
    (cond
      ((in_rect px py (+ PANX (u 2)) BTNY0 BTNW BTNH) (try_forecast))
      ((in_rect px py (+ (+ (+ PANX (u 2)) BTNW) BTNGAP) BTNY0 BTNW BTNH) (try_jump))
      ((in_rect px py (+ PANX (u 2)) BTNY1 BTNW BTNH) (open_text "操作说明" TXT_HELP))
      ((in_rect px py (+ (+ (+ PANX (u 2)) BTNW) BTNGAP) BTNY1 BTNW BTNH) (do_save))
      ((in_rect px py (+ PANX (u 2)) BTNY2 BTNWF BTNH) (toggle_cheat))
      (else #f))))

(define tap_act
  (lambda (px py)
    (cond
      ((== mkind 1) (text_next))
      ((== mkind 2)
       {
         (define i (Math.floor (/ (* 1.0 (- py MDRY0)) (* 1.0 MDRSTEP))))
         (if (and (>= i 0) (< i (length m_rows)))
             {
               (set! m_sel i)
               (menu_confirm)
             }
             #f)
       })
      ((== mkind 4)
       {
         (define f (jump_cell_floor px py))
         (if (>= f 0)
             {
               (set! m_sel f)
               (do_jump f)
             }
             #f)
       })
      ((== mkind 3) #f)
      ((< px PANX) (tap_map px py))
      (else (tap_panel px py)))))

(define sample_touch
  (lambda ()
    {
      ;; 宿主模态框（退出确认框）关闭的那一拍：把在途手势作废——用户点的是宿主的
      ;; 按钮，手指可能还按着，不能让这一下变成地图上的"点按移动"。
      (if (App.modal_closed)
          {
            (set! tgest 0)
            (set! tprev 1)
            (set! tdrag 1)
          }
          #f)
      (if (Touch.is_pressed)
          {
            (set! tlx (Touch.x))
            (set! tly (Touch.y))
            (if (== tprev 0)
                {
                  (set! tprev 1)
                  (set! tgest 1)
                  (set! tdrag 0)
                  (set! tdx0 tlx)
                  (set! tdy0 tly)
                  (set! tpress_x tlx)
                  (set! tpress_y tly)
                  (cancel_walk)
                }
                #f)
            (if (and (== tgest 1) (== mkind 0) (in_rect tlx tly MX MY MAPW MAPH))
                {
                  (set! ddy (- tly tdy0))
                  (set! ddx (- tlx tdx0))
                  (if (or (> (Math.abs ddx) DRAG_PX) (> (Math.abs ddy) DRAG_PX))
                      {
                        (if (> (Math.abs ddx) (Math.abs ddy))
                            (if (> ddx 0) (try_step 0 1) (try_step 0 -1))
                            (if (> ddy 0) (try_step 1 0) (try_step -1 0)))
                        (set! tdx0 tlx)
                        (set! tdy0 tly)
                        (set! tdrag 1)
                      }
                      #f)
                }
                #f)
          }
          {
            (if (== tprev 1)
                {
                  (set! tprev 0)
                  (if (and (== tgest 1) (== tdrag 0))
                      (tap_act tpress_x tpress_y)
                      #f)
                  (set! tgest 0)
                }
                #f)
          })
    }))

(define key_act
  (lambda (k)
    (cond
      ((== mkind 0)
       (cond
         ((or (or (== k 1) (== k 119)) (or (== k 2) (== k 115))) { (cancel_walk) (do_dir (if (or (== k 1) (== k 119)) 1 2)) })
         ((or (or (== k 3) (== k 97)) (or (== k 4) (== k 100))) { (cancel_walk) (do_dir (if (or (== k 3) (== k 97)) 3 4)) })
         ((or (== k 76) (== k 108)) (try_forecast))
         ((or (== k 74) (== k 106)) (try_jump))
         (else #f)))
      ((== mkind 1)
       (if (or (== k 13) (== k 32)) (text_next) #f))
      ((== mkind 2)
       (cond
         ((or (== k 1) (== k 119)) (menu_move -1))
         ((or (== k 2) (== k 115)) (menu_move 1))
         ((or (== k 13) (== k 32)) (menu_confirm))
         (else #f)))
      ((== mkind 4)
       (cond
         ((or (== k 3) (== k 97)) (jump_cursor -1))
         ((or (== k 4) (== k 100)) (jump_cursor 1))
         ((or (== k 1) (== k 119)) (jump_cursor (- 0 JGCOL)))
         ((or (== k 2) (== k 115)) (jump_cursor JGCOL))
         ((or (== k 13) (== k 32)) (do_jump m_sel))
         (else #f)))
      (else #f))))

;; 方向 1=上 2=下 3=左 4=右
(define do_dir
  (lambda (d)
    (cond
      ((== d 1) (try_step -1 0))
      ((== d 2) (try_step 1 0))
      ((== d 3) (try_step 0 -1))
      ((== d 4) (try_step 0 1))
      (else #f))))

;; 按住方向键连走：按下沿由 (Key.take_press) 立即走一步，住手 320ms 后每 110ms 再走一步
;; （桌面上 Swing 版的 KeyListener 靠系统的按键重复，行为正好是"按住连续走"）。
(define key_repeat
  (lambda ()
    {
      (define d 0)
      (define now (System.timestamp))
      (if (or (Key.is_down 1) (Key.is_down 119)) (set! d 1) #f)
      (if (or (Key.is_down 2) (Key.is_down 115)) (set! d 2) #f)
      (if (or (Key.is_down 3) (Key.is_down 97)) (set! d 3) #f)
      (if (or (Key.is_down 4) (Key.is_down 100)) (set! d 4) #f)
      (if (not (== d rep_dir))
          {
            (set! rep_dir d)
            (set! rep_at (+ now 320))
          }
          (if (and (> d 0) (>= now rep_at))
              {
                (set! rep_at (+ now 110))
                (do_dir d)
              }
              #f))
    }))

(define drain_keys
  (lambda ()
    {
      (set! kc (Key.take_press))
      (while (not (== kc 0))
        {
          (key_act kc)
          (set! kc (Key.take_press))
        })
    }))

;; ============================================================================
;; 新开局 / 主循环 / 启动
;; ============================================================================

;; 启动自检：27 层用到的每个图块 id 是否都有贴图（缺了就打印出来，绘制侧有兜底色块）。
;; 用 (Gfx.image_size) 只读文件头，代价很小；也能提前暴露"素材没挂上"这类问题。
(define check_assets
  (lambda ()
    {
      (define seen (Table.make))
      (define i 0)
      (define id 0)
      (define miss "")
      (define n 0)
      (define sz '())
      (set! i 0)
      (while (< i (* N_FLOORS 121))
        {
          (set! id (get_item lv i))
          (if (Table.contains seen id)
              #f
              {
                (Table.set seen id 1)
                (set! n (+ n 1))
                (if (number? (Table.get TCELL id))
                    #f
                    (set! miss (String.concat miss (String.concat (String.atom_to_string id) " "))))
              })
          (set! i (+ i 1))
        })
      (set! sz (Gfx.image_size SHEET))
      (if (null? sz)
          (set! miss (String.concat miss "tiles "))
          #f)
      (set! sz (Gfx.image_size PLAYER_SHEET))
      (if (null? sz)
          (set! miss (String.concat miss "player "))
          #f)
      (display "MTASSETS ids=") (display n) (display " missing=[") (display miss) (display "]") (newline)
    }))

(define newgame
  (lambda ()
    {
      (define pos '())
      (build_lv)
      (set! floor 0)
      (set! maxfloor 0)
      (set! pos (get_item INITPOS 0))
      (set! pcol (get_item pos 0))
      (set! prow (get_item pos 1))
      (set! facing 0)
      (set! level 1)
      (set! hp 1000)
      (set! atk 10)
      (set! def 10)
      (set! money 0)
      (set! exp 0)
      (set! ykey 0)
      (set! bkey 0)
      (set! rkey 0)
      (set! it_cross 0)
      (set! it_forecast 0)
      (set! it_jump 0)
      (set! it_hammer 0)
      (set! fairy_done 0)
      (set! fairy_power 0)
      (set! sword15 0)
      (set! shield15 0)
      (set! won 0)
      (set! cheat_on 0)
      (set! cheat_da 0)
      (set! cheat_dd 0)
      (set! cheat_dm 0)
      (set! cheat_dy 0)
      (set! cheat_db 0)
      (set! cheat_dr 0)
      (set! walk_path (newl))
      (set! mkind 0)
      (set! d_map 1)
      (set! d_pan 1)
      (set! d_str 1)
      (set! d_mdl 1)
      (set! toast "")
      (set! toast_until 0)
      (set! msg "滑动/方向键移动")
      (set! t0 (System.timestamp))
      (set! last_sec -1)
      (set! anim_at (+ (System.timestamp) ANIM_MS))
      (display "MTNEW floor=0 row=") (display prow) (display " col=") (display pcol)
      (display " tile=") (display (tile_get prow pcol)) (newline)
    }))

;; 常规一拍：输入 → 逻辑 → 绘制
(define game_tick
  (lambda ()
    {
      (define now 0)
      (define sec 0)
      (EX.check)
      (drain_keys)
      (if (== mkind 0) (key_repeat) (set! rep_dir 0))
      (sample_touch)
      (set! now (System.timestamp))

      ;; 图块两帧动画（只在没有模态框时切，省得对话框下面白重画）
      (if (== mkind 0)
          (if (>= now anim_at)
              {
                (set! anim_at (+ now ANIM_MS))
                (set! frame (if (== frame 0) 1 0))
                (set! d_map 1)
              }
              #f)
          (set! anim_at (+ now ANIM_MS)))

      ;; 自动行走（点地图远处格子后的寻路行走）
      (walk_tick)

      ;; 战斗推进
      (if (== mkind 3) (battle_step) #f)

      ;; 浮条超时
      (if (and (> toast_until 0) (>= now toast_until))
          {
            (set! toast "")
            (set! toast_until 0)
            (set! d_map 1)
            (set! d_mdl 1)
          }
          #f)

      ;; 计时（秒变化才重画消息条）
      (set! sec (Math.floor (/ (- now t0) 1000)))
      (if (not (== sec last_sec))
          {
            (set! last_sec sec)
            (set! time_str (String.concat (pad2 (Math.floor (/ sec 60)))
                            (String.concat ":" (pad2 (Math.floor (mod sec 60))))))
            (set! d_str 1)
          }
          #f)

      (if (or (== d_map 1) (== d_pan 1) (== d_str 1) (== d_mdl 1))
          (render)
          #f)
    }))

;; 每拍入口：文件选择器活动期间把屏幕与输入整个让给它（组件自己画、自己处理输入，
;; 并且会消费 (App.back_requested)，所以那时**不能**再调 (EX.check)）。
(define tick
  (lambda ()
    (if (== fp_on 1)
        (fp_tick)
        (game_tick))))

(define boot
  (lambda ()
    {
      ;; 先装退出按钮（layout_init 要读 EX 算好的按钮矩形来让面板首行下移），
      ;; 再算版面，最后开局——newgame 里的 say 要用到版面量。
      (EX.install_with redraw_all)
      (EX.on_resume relayout)   ; 从设置页/后台回来：可能改过字号，重算 + 重绘
      (layout_init)
      (newgame)
      (check_assets)
      (redraw_all)
      (set! _timer (System.set_interval TICK_MS tick))
      ;; 启动时先看有没有存档：有就问"继续游戏 / 新游戏"（继续 → 文件选择器挑存档）
      (if (== (saves_any) 1)
          {
            (display "MTBOOT saves=yes") (newline)
            (open_menu "发现存档" '("继续游戏（选择存档）" "新游戏") '(0 1) 4)
          }
          {
            (display "MTBOOT saves=no") (newline)
          })
      (display "MTSTAT floor=") (display floor)
      (display " hp=") (display hp)
      (display " tile=") (display (tile_get prow pcol))
      (display " sw=") (display SW)
      (display " sh=") (display SH) (newline)
    }))

(boot)
