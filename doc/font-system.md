# 字体系统设计

## 目标

1. 三套内嵌字模（12px 黑白点阵、12px Alpha、16px Alpha）始终保持**头文件形式**，
   并**无条件编入所有目标**（Linux / WASM / MP135 / LuckFox / ESP32 / Android）。
2. 字形来源只有两类：运行时 TTF 与内嵌字模。
3. 自动回退链只有一条：**TTF 可用则用 TTF，不可用则回退内嵌字模**。
   “预置字库”是用户在设置页做出的显式选择，不是额外的自动回退层。

## 模块边界

```text
font.h                 字体身份、font_style_t（解析结果）与字体管理接口
font_manager.c         字体目录扫描、family/字重配对、选择持久化、统一解析与回退
font_baked.c           三套内嵌字模的统一访问层（点阵查表 + Alpha 分发）
font_baked_12.c        glyph_12.h 的隔离编译单元
font_baked_16.c        glyph_16.h 的隔离编译单元
font_ttf.c             stb_truetype 后端：加载后的度量计算与字形栅格化
font_scale.c           语义字号（小/中/大）→ 像素字号、用户覆盖与持久化
font_charset.h         由 tools/charset.txt 生成的 7540 码点表
gfx_text.c             文本 API、字形缓存、排版与绘制（从 graphics.c 拆出）
glyph.h                内嵌 12px 黑白点阵（生成物）
glyph_12.h             内嵌 12px Alpha（生成物）
glyph_16.h             内嵌 16px Alpha（生成物）
```

`graphics.h` 继续声明 `gfx_font_*` 公开绘制/度量接口；实现都在 `gfx_text.c`。
`graphics.c` 只保留像素、裁剪、混合等绘图原语，不再包含任何字模头或字体来源逻辑。

## 字体解析

`font_manager.c` 把公开 font id（历史字面 id / 语义档位 / 显式 px + 字重位）解析为
`font_style_t`：

```c
typedef struct {
    font_source_t source;       // BITMAP_12 / ALPHA_12 / ALPHA_16 / TTF
    int32_t px;                 // 实际使用的像素字号（回退后是 12 或 16）
    int32_t weight;             // 实际字重（合成粗体时为 REGULAR）
    uint32_t generation;        // TTF 数据代际；内嵌字模恒为 0
    int32_t line_height;
    int32_t baseline;
    uint8_t synthetic_bold;     // 1 = 由绘制层做 1px 横向膨胀
} font_style_t;
```

解析顺序：

1. `GFX_FONT_BITMAP_12` → 内嵌点阵（行高 13 / 基线 12）。
2. 当前不是“预置字库”选择、TTF Regular 已就绪、且请求 px 在 8..48：
   - 请求 Bold 且配套 Bold 已加载 → 用真实 Bold；
   - 请求 Bold 但无真实 Bold → 用 Regular 字形 + `synthetic_bold=1`；
   - 否则用 Regular。
3. 否则回退内嵌 12/16 Alpha：比较请求 px 与 12、16 的距离，平手取小。
4. 行高与基线永远取**最终选中的来源**：内嵌值直接来自 `glyph_12.h` / `glyph_16.h`
   的 `MCU_FONT_LINE_HEIGHT` / `MCU_FONT_BASELINE`，TTF 值来自 provider，不再在图形层
   写死第二份常量。

TTF 数据代际在加载/释放/切换 family 时递增；字体切换后旧缓存条目即使尚未回收也
不会命中。

## 字形缓存

缓存位于 `gfx_text.c`，键为：

```text
(source, 实际 px, 实际字重, TTF generation, codepoint)
```

因此更换字体、字号变化或粗体切换都天然区分；`gfx_glyph_cache_flush()` 只作为
诊断/强制刷新保留。缓存槽位 48×48，放不下的字形走 64×64 的回退解码缓冲。

## 数据生成

- 字符集唯一来源是 `tools/charset.txt`（7540 个码点）。
- `tools/gen_font_subset.py` 从它生成 TTF 子集与 `font_charset.h`；
  `--header-only` 可只校验/重生成字符集头。
- 内嵌字模仍由 `tools/glyph.html`（浏览器 Canvas 提取）生成，格式与运行时 TTF
  栅格化口径保持独立；生成物就是运行时的兜底数据。
- 已删除无引用的 MiSans 12/16 与 Maple 16 字模，以及对应的
  `gen_misans_glyphs.js`。

## 编译开关

只有字重相关开关 `LLOS_FONT_BOLD`（是否允许加载配套 Bold 文件）保留。
`LLOS_FONT_BAKED`、`LLOS_FONT_TTF` 已移除：内嵌字模始终存在，TTF 始终参与运行时回退。
