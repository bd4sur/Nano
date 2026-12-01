#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_app_icons.py —— 灵机主菜单图标生成器（36x36 PNG / RGBA）

主菜单用 `icon/<id>.png`（存在则用，否则回退 icon/default.png），见
infer/ui_main_menu.c 的 s_scheme_app_icon_override。

几何参数与 tools/gen_bird_icon.py 完全一致（36x36、圆角半径 9.0、边距 0.6、
4x 超采样），圆角外形由本脚本实时计算；图标内容（原图里不透明的那些像素）
以紧凑数据内嵌在文件末尾，逐像素还原，因此：

  * 原图不透明区域内的每个像素（颜色 + 不透明度）与原图完全一致；
  * 圆角/边缘由 RADIUS / MARGIN / SS 生成，四角按最近内容色补齐；
  * 不依赖 PIL 等第三方库。

    cd infer && python3 tools/gen_app_icons.py              # 全部 -> icon/gen/
    python3 tools/gen_app_icons.py /tmp/ic home music       # 指定目录 + 子集
    python3 tools/gen_app_icons.py --list

重新打包某个图标（有 PIL 时）：
    im = Image.open(p).convert("RGBA"); ...
    不透明像素写 (r,g,b,255)，其余写 0；再 lzma 压缩 + base85。

没有 PNG 原图的 App 图标（infer/app/ 下未放 icon/<id>.png 的那些）由
 tools/gen_app_glyph_icons.py 用同一套几何程序化绘制，不写进本文件的图库。
"""

import base64
import lzma
import os
import struct
import sys
import zlib

# ---------------------------------------------------------------- 几何参数
# 与 tools/gen_bird_icon.py 完全一致，勿随意改动。
SIZE = 36
SS = 4                      # 超采样倍数
RADIUS = 9.0                # 圆角矩形半径
MARGIN = 0.6                # 圆角矩形离画布边缘的留白

OUT_DEFAULT = "/home/bd4sur/linglong/icon/gen"


def rrect_cov(x, y, x0, y0, x1, y1, r):
    """点 (x,y) 是否落在圆角矩形内（与 gen_bird_icon.py 同一判定）。"""
    if x < x0 or x > x1 or y < y0 or y > y1:
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    dx, dy = x - cx, y - cy
    return dx * dx + dy * dy <= r * r


def decode(name):
    """解出 36x36 内容色：rows[y][x] = (r,g,b)，无内容处为 None。"""
    raw = lzma.decompress(base64.b85decode(ICONS[name]))
    assert len(raw) == SIZE * SIZE * 4, "数据长度不对：%s" % name
    rows = []
    for y in range(SIZE):
        row = []
        for x in range(SIZE):
            i = (y * SIZE + x) * 4
            row.append((raw[i], raw[i + 1], raw[i + 2]) if raw[i + 3] else None)
        rows.append(row)
    return rows


def fill_edges(rows):
    """把轮廓外的像素用同一行最近的内容色补齐（竖向渐变因此能延续到四角）。"""
    for y, row in enumerate(rows):
        known = [x for x, c in enumerate(row) if c is not None]
        if not known:
            rows[y] = None
            continue
        for x in range(SIZE):
            if row[x] is None:
                k = min(known, key=lambda i: (abs(i - x), i > x))
                row[x] = row[k]
    prev = None
    for y in range(SIZE):                       # 整行无内容时借用相邻行
        if rows[y] is None:
            nxt = next((r for r in rows[y + 1:] if r is not None), None)
            rows[y] = prev or nxt
        else:
            prev = rows[y]
    first = next((r for r in rows if r is not None), None)
    for y in range(SIZE):
        if rows[y] is None:
            rows[y] = first
    return rows


def render(name):
    rows = fill_edges(decode(name))
    inv = 1.0 / (SS * SS)
    out = []
    for py in range(SIZE):
        line = []
        for px in range(SIZE):
            hits = 0
            for sy in range(SS):
                for sx in range(SS):
                    if rrect_cov(px + (sx + 0.5) / SS, py + (sy + 0.5) / SS,
                                 MARGIN, MARGIN, SIZE - MARGIN, SIZE - MARGIN,
                                 RADIUS):
                        hits += 1
            if hits == 0:
                line.append((0, 0, 0, 0))
            else:
                r, g, b = rows[py][px]
                line.append((r, g, b, int(round(255 * hits * inv))))
        out.append(line)
    return out


def chunk(tag, body):
    return (struct.pack(">I", len(body)) + tag + body
            + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))


def png_bytes(pix):
    raw = b"".join(b"\x00" + b"".join(bytes(p) for p in row) for row in pix)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def write_icon(name, outdir):
    data = png_bytes(render(name))
    path = os.path.join(outdir, name + ".png")
    with open(path, "wb") as f:
        f.write(data)
    return path, len(data)


def main(argv):
    args = argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__.strip())
        return 0
    if "--list" in args:
        print("\n".join(sorted(ICONS)))
        return 0
    if args and args[0] in ICONS:
        outdir, names = OUT_DEFAULT, args
    else:
        outdir = args[0] if args else OUT_DEFAULT
        names = args[1:]
    if not names:
        names = sorted(ICONS)
    unknown = [n for n in names if n not in ICONS]
    if unknown:
        sys.stderr.write("未知图标：%s\n可选：%s\n"
                         % (", ".join(unknown), ", ".join(sorted(ICONS))))
        return 2
    os.makedirs(outdir, exist_ok=True)
    for name in names:
        path, n = write_icon(name, outdir)
        print("已写入 %s（%d 字节）" % (path, n))
    return 0


# ---------------------------------------------------------------- 图标内容
# 每项 = base85(XZ(36*36*4))：原图中不透明的像素写 (r,g,b,255)，其余写 0。
ICONS = {
    "album": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXs@Ld1^Zcud<|78DlcLoPs?-54z_Ds(C;oU3+TANZDF8_R%h+)w>#r|aod}EvLu"
        "(MA>L^0|%?WRi^kDNRf5BN{`wn=H-B9e_miZe%UpOn|af&g_OS_}m@Tw>bvzyXfo7@7h)%TuNZ0>XQsAWZud`}IajC-xIZcP"
        "@{s1W5H-eXHJ?pUYIF+#r8;Kn|*Gbo*&<9th(UD7!k3a^*4dhLn>*ybuT)Bp$88-=l0-RNIAA!eZ?h(g_~*+ryyyv?{PQ%HD"
        "}Hf`hI?6bc=-OI~t{BTfj(9k3EhOXqPk2_gv^FzEJ{ke9Z+wrgG?Z8t{YeNaN9T~4SjDjO>Ih@o=%<%E!cIsF+1-Q%Z}6m}<"
        "dMA|}43R8<PTZOe!T?Yr%0Ic9*H9@53a2C?bilzB6^S=yzw})Wn*?}W|PywP*$eaElW6%^Zv%cgYs_LoByLJh0NzYj_IQVqq"
        "62-weKPlY*Bsldpx%{A+x4MczBuDM;+Oz|^Sxw&sCHl#)e_WmLDPBOFOd#rn&Ru~!Wl3SU@X3I{9%pdoPDlHX0&t$Iw@gYBL"
        "tf|ZT}dQg@}1^NnY;D!Ou*B1OUsT45Jkuy2zUvTqa1x~&+-hAU!$i-j6Kn!z)U}JC252LN{BNh_hhDfKjjjYCRzn1fj{IKy8"
        "$TBzdv5cx(Q|fxPq{%sMtasgTT(^U=z*BNq%&S2I-LRF%vAT;PB#ob+in2sbkERWuFBKu~`dem6T+3;3opJ6wk$ySUcgb5b8"
        "aVM|r~cvY0{2nf+)qLMEt@$u<_b@QDiTakdRsuOuCs-pYkqKo!_*5-`FQHfg1DI5xj1-%~N@s;$0N2a~N7>hm0APcBbeI|R`"
        "wo!^<<u&&>#C@XT9o9G-Q2X)i3_^&`{Dp(&TIg!o##w*;HkO4xjTMpeg?54iP0nix*zTxb>slb+3^p(9yz+`OTSkt0jF(~^&"
        "wWYr)Df>sd!nrtN>QDdxEabUyBy8YV00E2!z$gF!fDCkHvBYQl0ssI200dcD"
    ),
    "animac": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXvid_HzZc`O3tAX*<x+Hr}PblU_cCljCTUn*uZ;E&#2nu$D9D7|9TMJ5t=~v!&Z"
        "qek4(E)sf-h$QEG~K3r^|SPXLjHhLGq6UbBy!td`xLy`!1=o!i9PB|CZ+GVL9WrS@4bArM9WuXf^g{Mj48=*@nPWd!IEGH1#"
        "w@dnO7JcIiXERCF%h(^6Zk8UgUx>8z>5`4q(|--j3$v<T6!>!Z*X3;)yd-6CpIKi*&Ws7&#}l+cCu=JlV*&LS-jr%OuHvHq<"
        ">#-CIgk>~`uRRg|qyq`-lwoN6@2*wdOxgVfa=tJ%tQ75Cwi?*1VB0qK2_8E^&Zo?p_T3~O(`dk$!dp^`+wc1KG7mNksJ2b&F"
        "!njny_kfs|ARxv(x*xZs17xb0)E1&0xaf$DoKSawEnlDU6Vv<&PS~8Gx8ch~n%9z9?&F;7JAg&`au1KZ<=G^}wAv8D@xU-Cn"
        "aXZc_^nZ09+piIb)+bqU)o`+h&(XvY(E>S*%xGD5UI%v&2mUkc@_V!2<7)vAV37NC9o$9`SN8<2fDvu=ku8=1R1&cTTEx@tM"
        "0n-;;_+?}Vlf@z%ZX-_g<&h=rzug@0{+5p+;m;`t@Qbu4)%9~Xi$IfL+-(XE($=62RII=oBeJnh^nYOf$3lJ$YucUg0V_g;q"
        "N8^jMl*`{7t%c&9RAUa3i8dM(1%_*Tyd;9hL0{e~le(4%7H1cWKb(=P>8@5`P{RcIIr#km_6LQD&+BrS`dYL5_&)Y#Y_5w$="
        "hU;ESLml`ue-$|<i(k+k_yIBO&$R!zk!9gY9JJb?GgY0tYeMuE-TMwLL9Z=C9UCK>e9SXsxXf=5HmG@dp{Rm_tLB%FxbQ_LS"
        "EM>vv1`&ttqdd9)@$ME+1@4|w*(LzQs<BuA5Nf0f$F`I2r+D1M@Ib#gt<Iv}f{{hrnlCuucyadF%uOO7_%<9vyU_CO44x)xD"
        "6_Z47<}rEPpow~5t5=mo)*t(h0B+l#=}wdlp}j-Ff(5cfw&4n7Uaz_R(?S{d#o`VmVsiA&oTZ#nmYH6_e7&!DT~g?vGnjr|R"
        "U*kc?U8jxtNMT6S6A(cP%ONT5y3&*Am36|8DXHSaOG4gLOip)vIf6T8BbxR8j)bupl6oNJdEoK+ylf-*s0vRUB$9vTU;$+uX"
        "l~V(JXInhBC#^E>R$qLQrP}+-F7CuOWwvvWRPN2FgL`&Ufish=iMm7Nh7)%l{^x-F&K&{Q)ZToewaRw$1i;?%F4_=03|FY>s"
        "AACu&&R&}<!eeDNpI$960QqG#UqeeLQp8;F}++PDLeBl1r^>gAxA_nd-x{Z24|1lp2_u;`74lyoq*kcPhbmsOuplGeGU%m})"
        "YjJY>hNcJR)r+>OC_`5&;oQs)IMV_*d#m^tP&>~qd@D=%D-xc%*nAtGa2p4v{0N9fj>nJJr664XG^|8<P&(1tUoK+kMROJK0"
        ";{K%5xW#0o8XVp$P3aQkTzn|z6*|Z-G=L}_Dy>YFsUgIgojB&AMp|tFR{2GGmK2Su2+yUBAGE_qiWdI69g!XP7fcWJfFe+5&"
        "~vgicGG<eevu|$x-xWAW-Y{Pfo4?$w7q%jdt&WOvMPKi(r;Obdq<>?p@pFw^Oo`0nJ4%!RM3Ln>zqRr4$kz?F1+o0Og(qcv$"
        "J$BlE#K8MWfHdOK|bU4xRShdpNx-X}4&~mh7hYEb)_pZbjpXG>iy;_V|MJ??q56acmw{j;NVG;hd0&;>#zD>9T*ePG9h)Ftr"
        "}55TSf_tH%L^##93g%=)j#zY%3xlYoXUY8!ye63BTX;yDjIZ*OS`a<PKmoHM#Yo4FdK$wd+YDK-UQbEowH00000vwFn3CYX*"
        "^00E{8z$gF!VeZpAvBYQl0ssI200dcD"
    ),
    "bird": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXse_a3oZ!mkA$kk09n|T(iq%mDojv&48ZR^(|_e;AQ`X$qr9gQ$56)*dUT%1V?t"
        "SHaGJ0D;Ra$UxF7EfkJU7ZV0Ai_hqi_Y)FMPF7$NH|+6xtarTjmM@8xg(4A#WFdQin>c@010EW81>e69S<Q^h&NNkEJ-P*Zo"
        "!>o2>Rp%0;7E{z-_Y?7c)jrgD=?gd!$Zi?44k+&YQ+6Ivxsk?vh}mIixv0r`;0d3z&z~qch22HC?S&Ud@kiEf?5<(6tH(R<J"
        "9<+G{s8v?ee>T+|TQVxa|xdfMtqb%FY5M&|sHkIPET)CLETlzf6uSTd-=`aMp-`@7SU`05$^jhZwij7=^6epsSyRDJ5PXKR`"
        "w(vp<R276Xqt%0+z*Cue*juT-jTqWn&%&xJyUKS523#zAOF$rb}0^=K#qX0g)b(;}D%OMjs)B|MEzE1h<%F&+sESeT%0JPqs"
        "=BoWT#{&Vy+)*eW1XdIGvk7ta8$|Q~B0dM8A5!`K^zyAn<l<9<{_OgX4E*gm!fBpxJfF<_odII5{TRS8lQ9qDbMQP?Gv%Sh3"
        "ftl4QtJ3ILlu1ENIDr73klK^LoEkKf(sTobAnaV6k$OxAYAv&>Q%&IVI?QfaGd?wopQU))t558j;6I2ap8y4kX&xm<--U#E8"
        "$PA!46XV%m-2Trtgq@fb+~nr7FZHJ96C`POEOlMT(dQy4l6n?0qp=B%@g1SzIm}r6A`9I$%I3u+~2%fb4?;z{l&>Uzar6U8a"
        "i0wQ)aXzYUK3*TAlBLK#34+=$l|UB}_A&2s%5n*0FGa%Xn~2xwnvq&fhEvcU7QyH&KryMO=yX)%%sI=;TL00El?z$gF!b3_L"
        "`vBYQl0ssI200dcD"
    ),
    "default": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXtnOy(?Zcv4Jfbx%vijK<A{zknP2n6T+-AiQ`j?!(9z=NDdaV!lDUZjlieKUkRF"
        "BfK=k-UJ>6lW0*orXPqZ2D*%ajf`#LJ6Pm(mI7yU`Bp~l3SfsGXG<SSfq~TECArcBHW#jp@M;jG;%k7djyW&3-4RNPP-v3kl"
        "_d`x(F!nH`08@Ovnl89fA&vu6o@YykO=*3Hm9wjv@qzxN7N?*MIT)N05?G3;L?OGJ833fv0^VztfE6oh6hqJBrI!U)?((#wo"
        "U--jr;M5x@PRH=tNpYZ#J35tF^f%Do?#t%^6p`>r5-R66kj2&{TL(3;2!l?EB#1gs(PHm;z$b}d5Q!P~jne{R8va;f$EB=CT"
        "3-d+sh$eJzS{nO`$SUjG{G9$tJlqUUa2u>7;V>hw}0oyL}OIVijA~GC{q+wCXBaBCvdD`^ZpW24Ma*g>MDNigYclb>;8henK"
        "L>j8>*x}j_5uksF&<AdFDf>gZ<0h+>CNVigxIYZGmuuxGZchMyr-3%+2OL!;l69y^ks<K$Ml8Q#Pm3;PvZA*}n+X=<6?sV#`"
        "EPgYlB+j(Pbltv)~g@7p4%PGh_o&toq@Rtp-Bo$Cs*(muk^GBsIs^HW|K~@o(D~K8GRZMk&YlWe+{DN@Rit=C=JdrW5I2!{="
        "eLVq)jOfVY1clX*=av&~koLHRaLg#ZP0`v|L%Lp-w}@;lh&x_i8%oHtsUrE=p0ccBbKAZruY*joi%eq?ys$sg9O~Lb+&hFaw"
        "$7I*rTy?`D3(q^y1n{8jx3RC2uM8Hwxs^&J;BH+E&bP*o~GC(5pC#&#g`9l0r0G-tmoFD`qGpK*=lQ-{0=KOL6c(>>$&{->S"
        "UoJ_!`MR8Kw3d}e3z0m54qptzU2Gi9Ii}Bn4E#4P~zK#YJj9k*Z%sa%CLb}gQm%TB6RhVR+$eKU!&&5OugjL?n2$Y~uR7XH@"
        "b?<Mb`5;yGXhbT74ahURQwm!Ez+XyS4%Jg%-l(CkM*X2rZ9+8Ydx+nv3n(Y?qB#IKuM7t|Rbu|a?DG-=vTwdMp|aLYMh|r(h"
        "H!pV3I5Oo;ji?GXz4FD=qlV`*z(@Lg)J?{A8I7NzZK_<E=S$8MVymHC!Ef^Xn<{hn?$I&Q7PbZab=R>e-)Q$wM03saUrQ^%k"
        "T3MPAGV}?LKD-gV?Aj6khRVgAS)R>-C9HaDD&)00000!anVbpSit$00FfJz$gF!RdZo`vBYQl0ssI200dcD"
    ),
    "dict": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXsrd<F4Zc!KyN%gP(ZrBas4mPHP`N8QXSSl!Y`UkLa>X43)dSHBL{wO*gvQDO-f"
        "1AV)<|x>os!z2w@hwZ~)a%5P&SLI6coMWh1!X##n>Par5zR$;yPVL>b|$sgykxUc0;&GT&ST#rx9st~=mEYyaO4P47>Vu=Fg"
        "v0<?(ZWYCBEs}7R(Y3EOPn@LRdhEfVy5DnOgt7WO}K@-H3<x2JqM<pW>3=89?A##6$n_;u!3BiPoOpQGiH@Vaw9DR@>}b+ey"
        "fr6*+n+v(9e#g${G~M*cH0aenbZr&N&ch7aBh_Cxcr(mGh40dkoj6=#e)B2BzTbp-Ka@xiTn92KNT_#cfjiwZ!Z1atSiTFjA"
        "0I5#S<ne%7C1?RlEP<NZPmGEvV$(+Ys(dD}ZVsqh5uZ?BZ7xh-!;x8w6ze{AsIJ#+<9-*yJ(}~DgdcSe(ixjPQ3`@*P{8A}X"
        "qH~6gV(v68N>uu64}?=&h9!K=vnKB^DcTFK<E%aPME}AF4q442{*IDZcE&dp5Bv96Ij9wn{;Op2x#g_usso|DfeYW}SSQd$B"
        "f7_{^A}oq(M@vq{L;iQu&o}LboR|nS<_3aP<R@;Myn^|v3{JIHJ=MSm&DRID6u^@O??5R9tUEosa++9_oZ47oyY8p;TVJc$i"
        "h;j>(tHF2;!|mWnOQb;1?M(&BklhxC69P5yUP3uuyzHp~w1y7x!B0B^+$3O;n6B3x1+b0^I9pn_$+ah_$#Kczr`|(uOm1>$^"
        "Rk9cIr!ea{F<^n82tB^6npSbu%8<op^blx_jTux`iE<zI(fggHGSo#EiF<SMEM7jj+mgTRx)w<)(-hCIH1ybG0tKw`8|89d_"
        "_G4*Lxa=B5YiZ)akhFGQl00000<1_;Nu|+2400F`Uz$gF!OdW<7vBYQl0ssI200dcD"
    ),
    "ebook": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXs$Xx&cZc!}*cq6L@A>~IFBorR@9*fO!n^WqqOpU;t#pT1p{(ofhwol-KOZ&3An"
        ")?q<Ca_`z7=M~`6V>pC(PWW;SGESru-s+-JjpRn|HP!%5g=sOqgJ#bAvgK)Pc2q5|Dp-+2mM{kFroY9mf2<EI+!xtQCFMby<"
        ")tOHsfe()y)q7wJIwv7?U#@NhCH>-M&P7?bA88=duFqC6WCv`nxKZ;vc}n?&B;zEYZB@3C0#v=x9{M<5A2Z*Qgf9U1rTud%T"
        "qQ3@XWgb78*W`&f2#OX+rfT^Q9;+sdvFSKn|y5u#|ra0H|<5RfC7rR_J53P|bqr^4y!E{R)2PbF$X$U8biut=L!jBNuhvE0("
        "YgV^t_3-m;O9&Fa)sKbLvl{C7@QS|OR>x174+W+WSp%$vREMUYB7?3tZ+X^t60q$W7$c(I6)7A=gL&{EOaBlmxn=ohS4lx*7"
        "p=a8y4)@pb7y6@%Gdx1Qz;@ZK=Y>K9(GSCsxG0m2V{TgQIaq$~bs#LLhOqrkJ3c|>&bGTMlr^oBXbYwSty<iB9gMqHnV#YVy"
        "93hK6Rf@qeiu^{u;U&c;XI}Q_Y&XAZ0mnFu+i>80l(P7SYgwK*z=sC!-rb|8eTt8z@8LCzpW$**W!{Auvskx2#*j`vFwQDYv"
        "%2^BKJatvQ5*((sasEZ3@Yo6AFd8JJA%`@dMcnsO*ZrFPw1cNaVd6F9b2|r`>(@?1>gHdYt8cTIDo4n`}awPJW*My+6Rt0(2"
        "Jt7gYO9<<A8QIzTLO`HM1jJrr}n1vk6D`l=?f2YaDmnBLX02_lF+`$`qpDPHeB>b~xMSQdCYi??6)&0iWGLL~Ozf?@@>oeAC"
        "Uc-gfM-(w-x;yqml)pPv2t`QC6%-kFEBqt__JQ0!bML(;mPI`hERpo1puce4Cvj6}9@l4wRd|7wb00HC$z$gF!XZv%;vBYQl"
        "0ssI200dcD"
    ),
    "fanqie": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXuC0zgjZc#<M5p9{Z)DUY<M*9PxePT(@S#T%x*F~+1mPBJ&uCO8wc^<;fs-tIV-"
        "8xF%%zstf!pUwEx`{f2L2t?ZX_7Fbog`GdoQ$o<K3RMeK<2g1;XR%S4gR`@*G|st8ehLc+r#Ob{An>1>ZLbuub%82s<<<Uvb"
        "J+-_+s~RLCiU3Or0||7H6P<oeN=y6Qpi@kFFY*ky%c+r%mVO-LQimdF2|9UN#0|*l?U_bvl52y1<zPNg><kGi@~yAmsH^TOP"
        "t__7VEB$)aGjwen^k)ozdnjJ%7BQ<Jdykzt=<3WWnlxB}p1afA$s>MfRfj4MK#v)r#Rm1|dyUgx#a?Wqe?oR3epW))TgJ3-o"
        "nG*~ZCZRr~gUu?rz;$&`sh1))sMcL;9{hnNaHXTg0%gGoqLOj)$o4{_tULgKSiST-u`!AvpnAuf1>uzF3_;>x_5q(J)Z(lKs"
        "gsfDU#>q1Gu9xd{pxKh~qm%do_6@KchlhvL^!~jfYYG|;1|hm_H$Kf@gDA63cMTo6gaNL?7*V^jx|BA@aPt}*bX)x>Ff0ms8"
        "cr}35aA4Ffee>MC)*QZiff+bVHhH{F_TSN^#x9Xg)Y>vC;AE}9Fo29#|dcc1*V%%DP=A4)zby!fG_sk#jiGa@y}i;AbS?veE"
        "^trb{FG<@N;9-XWwduMbKb6TRd=fSJO1==Ta(nY#+0@QoIMDEw=ke#6OSji<r26g8@SjR+HFrW_3WEE3<n3Whsv6Suuzpwbq"
        "%dLiaV38KCg?bCB=!^<72V`zdB$3*xVaJW0eMsTLGukWdk0>2rd&Q6dbbUv@!y``1Ro2$v-F>Pgg>4yE`FFw(WUR%*c4Aa~#"
        "1{ma6<Vfs{(0Y}4Vr(Kb9Y=7-M?MD9=Yju`>XnsU%XI=`MH!wWWIi7gx^M`KVY5(`TbO?K&@CuHQVHoW#?P6uTDS7Qn_Qw3;"
        ")qaM!Z>C|vK>)U6+pDkp=N{knF#IL56vtq<dA~87@>)^`lpXX};FC0h7@5w&kAPZs24$W~^n^RcNB1IN74ZptqKHHwHpB<7J"
        ";y{-0k899*Zr0r>Hvp7?wk^J%#4tel+l47)Ot3nz&MXlRycnp$Ze#oZTcz)Z4vPWQ*LwM7F;aTM7!)XZkIjZDL`ZYActlEON"
        "lMJ4gxjkdDp6wHaxd!<`V~XxGz+Of(wy$<D-G&5p_p7BKLch`vZhJ#elS%5#q6x8hue{^sS~t2p*4hClU%*l5lp<hc<CP?N="
        "A6g0DfwoBW}XE0~Ba0%_y*`@T@SzE;a-?X>kBWC?|ggQtuT;-QOKsQ9RKs)cSZFa5f_-Mn;hpkXBTAS7`)gZ<0eICZ011p%Q"
        "NpXdi6?L>?dr_{KK_s0ML000009eQEb;GM0u00F@Wz$gF!Q>%h$vBYQl0ssI200dcD"
    ),
    "game": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXs@m&A_ZcxtLA6V3v0?i5tkgHg>X22P$VR7%sX*`#P6o4)0MS%{vm+Ua`$CJymj"
        "@7_1^F~j&v2|VNZyA*L$sDw)?POa97VkT^ciNBzTDD9^%KYI_o8)aJPGhF$uzU{9idJXaHVS7w8;Kev_lZL7Zf&D#{KD4CNO"
        "AlE797EO1va`3C(X0`8=b_jMC(nKZbc#B1V7LiD4v7a|B-8@DWCD!NKg@zh?KDe3e3ofM4sVtkVZv}oSw|z2XXz5_xDWXql@"
        "LCxhQv-$v|_)f&D;dNtSXLns=<`@cnImcoUqbn4sFNZ#CIa0N+@NeoAQn&j)@#v$u)MuEy&<#ED(`R8D+1x+r(cZD!C&nxzo"
        "%z3K{AO&OriKB*BEu@xh&C+x4wpRliW7Wz?&MPzYLo0%sJzSfo$jf61gyWtz|mu=iN$EminXgOjRzr;CneOLI*R3LdtdC0Z8"
        "y4VhYg`R2{*6V05^+rz8y(zz?J5@6x_m9{>?yU6tDb;C$*~l4=9V|kYQ~8-lU@(NpHesaqj@OAsqoUZ~=1O<*uy<!MrxT8x;"
        "iYeL4&i*a3=307Ku8M6V?bvK9637L+VG6pO04nXjI&Oh+<-+f*Ns4B(_uacB3jY2X(>LqF}$QZH5@!EdR%uiBeFl%6ZqmJ6`"
        "Ii(hx%s{H*s9Uj<24bga;ENzfkV@IJ0kG7{4IpEkJUMjNiB3@EXSY-%hBbr7Igg-^K8?r_EVRKhe>=_<`(XyCWA)Ild`M(6Z"
        "ZJTsZbubso(XXmP;sGQ<0eVid7dYefu~uuLf+IaMtP&$)jYw5Qtyi;{`{1!Vaq)1UHOg#wpro>aqbVj;qb2aDBP$)y_97&Gl"
        "JWyjx(RoZ8AKrXTwv}cjH2V}hy=~<C}AkwGl(`F$3tE942-XA<f%#N~Gq8;0*oOHm~-ZPb%orW2O^f*^O`S~)??LJqEjLW}a"
        "nQsWuYH!^M1Lv~PM@awx00000r?1SMNA?5f00E5#z$gF!CEqBnvBYQl0ssI200dcD"
    ),
    "home": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXsN?iZ|Zc^T@-@^EY&JAVr=Zx{&N9mXU_zJEOh&hr2j~no)H?+B&z>8M7>+0{-d"
        "6|<qZd}*d-Br2oN}Dui-xje>kHge$nJ-#(oqLbh!+p7LCfwUOCC)x^_Vu1y(D^%5=*r;k8Aq&7(@3{p1JcpC$tN7>P&jm-5M"
        "pg8|6H6b_VKODQ1U1+2QtC#jKK1IlE0cE`;88--<psL+=+N1>GEc?aM%8a=<=`S@lGoE9JOrTj6*`R_nq>NdUe67Ej(QnY@6"
        "+2oI8|`)wJ-g?bZ`5jMNgUF7}{II;?69$Qe}Uu=X_&U&SZ9gLuG%#?uLpKUG#EM8eZO1m%|~7~-JY=96_wySmWF_pATF&ZQx"
        "A!!<xVp2M&rLTs-kvZrp1E|-{>_ySw4c%4z1rLT%;;7FNh@Ee!Co5pncJwc^qgW}n$9GT+{*<v4$WrZrLbbPq=FVf7?+&|U6"
        "&&jjg5O^-BavesZE>3rvf*I8hl;V%M{x4yKZWb9K$u|JX4OK{hJD6Unk>ZTt&yJaOFcEZT>$XfIL)!>JzNA+ee6+#t#6<0`X"
        "wu>yA9YXpnb4o<Nlzs=JRqW3(A<p9_NY$;!J-qnh?q<ufYn|~%xA|e3P%5cE{)U{z*~SI`)V6YQL^3P@dvuozvX?{V8CIEMd"
        "z#6Q)FXjwt17{tHS$6B1p~TiC_85;8GK)^D7oy54euTfb?dT51*qs0%xg&gv|zxdPQ_LJLa&#EohpHda{1O2*At{v6Bn6fv?"
        "-P^Z)<=>fGpeOwH{R00HI%z$gF!+;iKuvBYQl0ssI200dcD"
    ),
    "linglong": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oX!9$f$cZcu2^5_<f*rX){aTlEsh%jf=ZCn=D+gOP&|eUOr)fU-bfWg8S%4o_vP>"
        "8I?Srf|xyG@|S%<gG5sECxix6O4wK_yA-3&7TAZV9ms+P}z5B+<Ipi8rV?Z9>ByFv4H<#F0ES4<gwy~M!KVm*!kGqwfnR?ZX"
        "u^gWI6d7zyhg2U?!=nS+PrDc&wn&xfi&yKSJBm6|gqq$InJe5HaHh_#bOn(#o@T$Gcqvv+=(?L7NC%_`^fjMf7+w7ATqV#U?"
        "W8d>Os>y>JB``Cb_f-MVqCOh0v#XZFF)?cVRFG4hB@Fq+GjQ;GqU7_`QWF-Pu{nn0H3KR}EHW;q-pM#;pqv_VyD6MjS;N(=B"
        "si8=vOhg;Az{9vQiG{`+`lDS##DHbxe?indwfRTH+#j!W3o`<|n;Kk$zur*tX!nNRYOL%+&p#uir_uT8*7AB^P&u81{Jr%AD"
        "t6MAcVD}8dUw4LUFrPPcmr(b5(m>f7aHlj``CeKVUlSOoW3$>ZE4vZEiT`U-OI{D`R)F;N6$jiAHC`IBOn@S8IzKbMwB4J^n"
        ";DTRfCUfeYx?C+EXI{=fg=2xGLu{tv)!m(@`R>WHrdUVHR(AsF)P(sN-a(Wsk=Z3S(4Rx`EDX@ndfO2yZ*d8Fvr&@BkeZ4B$"
        "Mvd;OtObguj7EPvnnfhy4%`Ef4*-_MH8E@37ZbPJC0#=y7Bz8a_itLbUM$`G-iv!Hku;qE;J<8<J&Wt}^0&OW0G-U-(#c?_j"
        "RNXeHs0gb(`xq`ZK5E}JZi_1b9-XRD!}Z96wb)a)xgl6u#fmzCjC4Du_SQ)oP!%-b>MmvCl~toUv$eZyi>jR=w(UaGZuS|NH"
        "`xCjX#e2y+CxQOw#Xah621CRmr2NbABqGYN%fx1nOg$<!+p*+Dfl<oTnqD`%9a-R@j)YF_T!@`$E4i%v)8#781gKW*#;euEZ"
        "%2PBovAye4@oHy(EQl@Y*@>62<H69a4}~}z0DuEV)D+OKRN@nR6>*A(2FMG3W;1v6@j&a}eOGUW`ekPHye2f+r!{a%7Jrm%^"
        "HdHJT?F1#bseO!az~*gikYO(j0T2iL=n;yodC%g_3yXkQJA07H)eN@e1OXxqT_~f*Eok7`X=+jQLBRI$L&YX#2&8ehno<Hn9"
        "<|~%f>*tf?rWUF&+(-CPZ(HkCyKjT4l;{MO8aP717$J_UVhfl#f28wb*ykv-%KZdH@l;OvyiA&A7K^vPr8?r-ugm51+MaToc"
        "*$@+-obaa~sW@^rOS$}S`Tn@o5r90mnjrB}bF$AjVg*w=4mY0sifC_$=6`kE}*Xoy`zr^kv0RmP<rHK)%sW64VC6}sM6jx{Y"
        "tLYNnRC5`hy?;M#1p6tRQvakoIO5_)0jw;PP=9%D=3>^BYcj&bttfK!7{N}=9MoNAhk<LWc)QKTw$?s5OU{Vfv3yNrxxZ3*4"
        "QpYM@XN)tij{cDFTaLypf8X0@Pz5JAjWY4dQx$1xJ~_3xCZJ89FVcV?(0Y>E<3H*@<f$g1fagPCpm^0&uKnc4B@@(ZRtgO?E"
        "~d9eTY~N{<Tv5a(p>3II%i@afK4C~`8ubPjEC=3Wqnil)Ue<<O0G`ijT`kCOd~FtoK+Cx#nE)BTfhf2a2}|b1=mnlN(7W?e%"
        "<)h;F=gVCe1cJ1dVpT?4sU$94{D`jJABdaY|?%XP&&@@pXd8d{>>?8yZ{wxLgxN-W=Q4=aBO-Mh(KcqqKQD^R3>?phVRq+B<"
        "tfR?ue7NIK(#R+LLzsl=~jnNBkr<%I}J654iY(wA2wo93Gx<0lcJ<eX-g`8WP<v<3yelZh%TI6Tvr#}2CGkqz9c3mzjv&OfB"
        "U(q269YX(JDZ$bsybfDU7Y}teVI_bI8i&k7X0JsTXyC>?x_^+nx$hDkCX#rkO&qiM;rNCPBd~(XN*KJYj$fZs(f5asBuw0<D"
        "c}uqTYs11|X`>eFL9MMF-n&G%Gyt+N=lVd4;TLJ)hoxyYY@Jd#V7G|*GbyvFa7XzKJ|kjbI6tB!bDzqXWB9&ows|hN5Vdt^M"
        "ab@zu(+BJ9)O9G{gKagq<A}dmAfDy@E~RsB=pA%Y<Zx0oVHUbJ}#wo!}|pvwfsvDBjr~TVY*d6+LT9-?j8a!V@10cv+CdgT~"
        "<CD@Q|iCI#4E@01`l_yA%`IAzeUNf&2a{eQ$HSzvNA|F!8M(0(gd*gNT-kmbG%3R&<08u(rm(0&3?PJX*$fvG(+C+OIYYg)H"
        "eO-vehO(gtxfsEX$mAME$IrvUz;VU%BIk5l*bA3iW4_>yPf3|rZmFkqA$6GH7O{w<=)PyTDYaiOY6!wt);%><{j)LVD}wrBj"
        "R-psj^Nwd)?LB^FApylz53r2W#kh6T!XVYX>PW(lAu?-os28Fvl<S!Rxvz2~A+xj|O5ZptPEEGbqcx{uAM6I7``8GaK6UUJv"
        "PA9p2m_+`*WR2xCeapP;OZVxkCM2vvOC^tK<hOksG<^}r&|}v%c-$H0aXWBv>7@K1NdiM`lwao>tf+B8(3f}iJ|=zVyz98#="
        "ssOImM)A?0|&8c5k?IOQJ1t5xiFlq!{W}Nd%qyho{O(l`#3CveA@%&=eV`K6#*^p0Ms0TCGs*oJn8_#NSEg~si`V+G~2Md)>"
        "Z7LWTWO?eNwx7NY7`em*?{uX7+V2mzkH8L_nuZzNOa5i={g@5BbPTXi9eiIkF9ytF=5#UH{*RHH+q!>T%kDq!?s2w_3{gZ)}"
        "lsAUu|t_;y;}iS-MK%M?6>l`5!_w_3<d?YzPX=<^Mcw5g5>UV}DdIu)uKs!MavjrtG88xdcQqMK88kyCGxqBH1lKJ=3}YM%2"
        "~%tpA4=<#n`8pN@zJ7>(Y$65ojte6GfS|?r-)}N<HM)B$#Yv^U`#{YxJ6zjR^=I*TNQtxUR7n+Rys<o6DZlKHI<!D?t&gL76"
        "1FL`C?NVrcST!g!72(l6L!<bSktWE9Ia_Yb-u{XOKv-GXfZ!HXz_mgpkMcq<GC(Qal2gqjNPQ$-WF??cF4Y~e>S0sASq8sHU"
        "!Xhc#@O1~#&Yc2ZT&!0gR(s_e-O%uQ&SHvrPdb-c14K05MCP$4TaW<cW1`hak-DC-?l>fs1r8z7dM#BpObG0op0{F$l(y)th"
        "ba3CsDp8m-bI_bIPBv%JNn6Yj11EMD9*6wF1GiR`ahSz7cD6$8Brm#uVy%dmd3H<V+J!pzHSv)i6%P2iHipX^3CZ;-JF`Gl?"
        "0RrGrtO5cOKTKRjmU+9+eUDaHTH0C0+ghn7zR4Bm|MbY*+;oDhB}$F6AW3<8{-W=7;QLOrD)*s|gHLrbI}#ksxR-_0uuoI=;"
        "W1_raHP$-aE00000YQ3?0XsAx~00Fubz$gF!(kyqavBYQl0ssI200dcD"
    ),
    "music": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXu&RqZiZcyAbX{7b2=d<qKLw#Ua5!#9%dwjK|&#^yT?a4$2wQI=vMvAnTyn}z<)"
        "tUjx7#yxn+CE2jhLnxPw(@$Q$D$ge?z8Rja9-lun=bN?9QIWgs^(38jTWL~Lu}BiFT<okeL!GGB&4B#xD~s3Q*GZ_d3pv#A|"
        "Vz#YsapeP*(}a@__r7ubgnR#|Q~!1h8{?g1m6R=5QtlA-hU`moz!1wwN%-onb1l`WHKngDifmESjkZ-2<y7Y&X_-7;_(}QEx"
        "lRj15!d<PFetemHmX^Iaar8sA}8qvuqWt(o{J<y|J3N7$P;IiFzqrFu(Q4w?kH4>kG%Y&rdcq|{sHo1|nGU7iV4sGfRzncw="
        "#_s(k>?V>f;w?EeR4Y3ELI*!^(i1|z08K~ocB+jAZ=18GXKZL7QcgN)$<!Nlhgk75*^;s4K?_iKtJ*!}ZJ2_QjvCvZz<{ZKO"
        "!pA73!acQpf=EMPGFntFw1`37ckfqjtmsiX9HA*jgkJ|US#~Q|Rj2of)8K`@(P+zj<#+KQ=4R>IcBLjYJWE3%C7nvB^VB(%f"
        "(e}>Cp<-#3pt0E<-C<!%EbK+)~3gRxnzsP*h_-giphl#5e^5P+~qSBMgA}Ft3TVy5aNk`n97kZrdc{(D`wwkh5|FfohOS6av"
        "#@T(<;Nt2bt;Ker@-HXe7ycGKb~DY#7X9RP)Fq?1f@kB$A8*jgvIxCGI|z2BPDWZ-tYJ7m2@Si2xNswherVH|-;NW5s`7uT>"
        ">682~@PmUPMIJ#%X}p0uxV2GDQiBzM-~p)Z+yMF_1(mwN9)%LDpSLJsn=TO|@{nZMpCX~4@L?6I`RA=Yr$5~C>FKdyGJy3UZ"
        "Kn_T1x6YsAJd8A_sj@wp=)+Vf0QfY*pI6<C|)Hg?uS&~uh%Yo=flEY5_LQGzcR6wg0dsSl0R|Svd0C=Dvp9$iXibJ*EF}iYj"
        "x+Ej0zup*PT$FXfbG<<}5-D(^=WJ3V4CG=<_ynb|YKcfNQ&DQ34}e-p`0nd4UfqUeTs4PDvT?2l%W{+Fc-L~!w<xKU0dD0=n"
        "dXGW5bxQ0y-GxrqOHM_xt%tL@P6H-g$Un6;Z|XMe112dehw09(7b$c3WrqL6O>-qai0*okS|^g@iMIiA>u3A<Yi%%#Z;_43T"
        "T9GAy^*oRLK16DI0X7uDoXEt)-tRu&8A3rU9%krm>O^nGnRTqWplSa{{ox{2eNi>k~f*@di&0_!-LXVPXarqo*cVc(jNRCA&"
        "$ca(mk+NNOTROuW-AuSKc|;o)0mVshFKTP0bNyY;0hwWJ=Bx<`g1uB}-b<?iq4b>1Msh+bKnHx=JMO-icvCyMp_n=Be7ZbG?"
        "ZMt~}!P{>~fwvU#YI{N&*ZjOL<+`Bbw#d!7rceMxX5da4TGL(E4BgfxzDXl$k)k?iu&LFVv`Y(RMhtNQz=%EIdXH0F!6hbzm"
        "wXQT}0`8@%-4u_j$g(;=BacD5l{xp|%BCOykxq0^yW*@^Lp?iOx-5lnoqUzIRA%IrzRWck`t3?2box}g)0>_PdLxdV40Jb?5"
        "n!Ex2b1(ckJwn@Qn9SwwC#76voK-XOP(WOX<n=V00000Zs>Tz9u1j700HU=z$gF!7I%p`vBYQl0ssI200dcD"
    ),
    "nano": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXu;9UR!Zc>*3et8C6^|K=^HEK%JXh*dT(D&xxPS7RVS3`ZcQc$-ZUV=PVp}Q%AU"
        "8&pTHF6;m<t}<hU?mkbl~p=*Kg3cv!1=z+C@j(1&+y$#{yBgd+PmVVsFigI%GAsL__%}$uO{57=iW4`1ZJ&EU?JM3#ORJB6f"
        "u6BP`@^f8}2EKcS4*M3@)J*WU$eUt#kqL#XjfKOnwid`0@Yh7|2%p&$a&ttCQmGA5aAQDyx(qV!XfvZ2(p@pI9jzy7&fs3!;"
        "M0vq?gMb2brmK3`kUCH$@0R(jm|yWQ>?1VfKNESe2F+rs}dOt%oSJE)-8Zd&_&5VJ_!{3(VDlIHBGu~K_52j6%e!hNTg?ft1"
        "cM2OFTFSobx8G&%JwmcpxKHWK<H0M7!hoV;-AxUf*XG!12hb-ifi2QW<+1Pj~&o4N_mmp~U@4zy)0?*-&{$12h<Hv!OVnFbF"
        "w2`U3C5no^1HCUjPE7bBL^NLJb<=M?iRE%xEGAZug61=p1Su&g_8M`x1iDK5oP+;dv`Q#{jSLWKopM|cN92-mnp;7)Hs!uLU"
        ";E$90REg+czDlXapT6Iec#Kt0ipV6YkrjjI(+;R&nLYBgk?)f8|HsJT$E_<bJy-N+A_3z-XWXv@-SeUWPfWVvYyfSUCk(8_6"
        "O03TM<u9WIV%0v?xQZi?ddxXFoSa&y+BjZ#$7(@xUsstdhWT|I4}j>E>g@IPnaO6t0Mg{b$DDE=D~Qxzi^NHkKSxsf$T_;A)"
        "}HZRdM|vpPJ6s}&KqFT47Ct{!3Hyv}s+4yZ0ATLGWsSHS7<UBqmEd*22CSWebx-{5C1wJo^k?b?ev0AD>{1c~BDln6VqycI)"
        "Gl(V_ACd3(BGXrCxojPmX-6O5df|OJ=O8#+pn4esg56<cArT_q$1DSbozbC6@8zK$}5Wo4|wK7~>#qPUWx+E(dun@|RH$RJ}"
        "%v=MXyIUx)QCN*QDT$;%(;*^0L^<x2%xQxCcB;yKM*aavoYn26UFMH@t5*u9xYOv|(<`j`!%{*oFP)^M4-=0V9rPehaP?C><"
        "P<KHQBRA6T1Pz52>UIIT7!MVZ>9mjc^t%<hXW{yGQ;(Qc{eUjdKcT$`)K*|9tR_JxWh>j(W~4NnJC<N8(LGcnvZd)8_Frnv$"
        "S`Vp%FQ5q`shW5A)N~)Rfheg>7bJx1Cs_tA~Adt1e^(i@#&$O4S%-D_L%HD*if!csJK^$(H0w(0$(L+Xc7F#~H=4y3kqJ!q@"
        "Ga=JH~Vc=yfG`9Ol(O26g~<_&l=7YRtJ&iW~m5&CGP9S!oqbahsS!F-e&H?%|aD991o*3t5$z#S8h4G3Z*G{WxDt#|jt{z4Q"
        "l9-vR9B;Hxc>>PiUz}|r7{813)KCJsI`}ZQ6a!?@`xM0ao43cC?rZ`31IEwveIbBZTgo0Jlf})uwPWD5_U|`1vH(k~%7}H6N"
        "&Qk|v!(F-$0kyNtFKRQ7JH9cu<)7UXW;!h5nwrbKbal*smAT2F9g$;+Xb`hke2=van3QMx#95xS!gW^B;(jW~G=+v6Q%O24E"
        "$3~^@85o{e}q==n|rq@u}m)*aT0ts<MpnV2vUQEd7o^VgCAuSXxoUHu&G1X5=Q_4ucJdG$2krn00I07z$gF!kd_AQvBYQl0s"
        "sI200dcD"
    ),
    "pedometer": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXt8eISYZcxns_v)h3$yoyE-G|+ARE*n<4EzLSt+A@Bl6d}Az=>^PtHvV1XY>kw{"
        "gG@-CNCfCkUWW-R;!EF4pxnckKLoRSTOiy062Lq0Bm`P2|ld0cO_ofsh@68{<z@<)j-pcKzTjb@esqqx5x2gmL`tb)OKFd%m"
        "v|NA4O3nsN#t9c|j9bHlGO%>JLzY?8WkPt8PrPlkxbh8z9I)hB_2dp)A$>oM65&$mLKQQ_=Ul4I4}aOGcd+p(fBU!{X1Slzz"
        "fqsr3UblTtJ!C_PU!gIKsbVPEX%I7Y{Xeh1p9T!hdJ?5Nwv=qmH6Ygf}q9@C;tLd8L&2gVq@+|o~zW53$g2W-JSNB6#0^AW6"
        "9;8mS;4Zmb=N_V1*8p2mrETY6CI!tV?eI)fr;l5NIB*20H^lu)d0W<;HHD%GM7RVS2)MQ)?=XfL#`0>ZC*ELWem=QSz=2lE-"
        "dt&0{ux4vL`hD$6?%h^qViO%I12_}<E5^<E0i3CGPJB6|H>yZVAC*o0ETtADD^9^mK!h_Zzp+l`>uve;<+R?!7{oG@<YNP`A"
        "AlHusJ^Iny)77z*?ECfe`_6V=0_%8$cG7qtBu=+<6X{pikM93;51ldbnutU5KoRFG8Do=AN7G7*7Db4M~J5IMANVjm%>3yQc"
        "@h^`xr=+S2%54e$(}j3*nbb(i!bYy-xSp0Rt4d&n0T{Oulxi+Sv!~iu3Or0=#0DIwe3Od*FmPB~_F$R3a8>hTL?`_xKn_$k8"
        "b88(>wm9;<$KodZzOC!DbID|2!U&k_o2e`i2hMr&V!5gBPHc@~>!xhbSuW_jjO6nP=OJUyhCXq63}&qvz_GntY6j?iDJhI!-"
        "(lB;ZlQl9Yk<m{WzN82-`X1m|BU&8*IfG1a&NW#siOTsOb*Yt*|EhT(0lgju+HWtSy(jagx!11d?4o7ydeVqi1#g6E5bfS>H"
        "aBA7Sh9=jrUe=P_N%R=%EW7~b^n@RPCSlt+?R6`IE^(2+HBc~5Uu*a3vZ2F6E%-MOp5^5L00000xZ)=79krc%00FiJz$gF!O"
        "DL7VvBYQl0ssI200dcD"
    ),
    "poweroff": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXtVO;<KZc#<n5Ld*<>9%AVNHoK-vtiYmW!LLNPO~rZj+u-NDT9UuE#>kVJFbf1k"
        "rU1Er6a)bdeoK#vhn$anE|L2yhT_b^E!{%JlNDA<yAz|arPj!GYMy2XxA;&$=)#_NH|-Y4QweilX<WEDR?>GyRm52)sV)<yR"
        "@V`ire{G#xVqnCPQr##|I!Hr+wjwL$GK57xUWj%JO+*TM6C=cJt+WBl)}3B8Ue7<-Y?x!eJ%$fa+B=)0qx(8atN!e(4uEAYZ"
        "0%2XL?iv3*2dX>$s@k@KoLiAj)+L?xkSHLxW}Q4g%+E0`2#E!Zh+{YW)kOcFovVJK_@_1xc;^!&#9iB1=22^tLT5tn%^f6WP"
        "l#kUZep4&2ex1)qe)~^XHKL%$_g|!FDkV#Qk5L|npcztl#HG+5@ZfSPQvL4l$B%PTwLrS}rOF~>Zza*SUeJH<;u=t*5B&u?("
        "P2HdM8!IW;A6eyBq2{?gOxkl|!R41(iwf9VU*nv9<y&LRfiUdo$QK)TShuNN;2_%|ghVNsy9M%Or^Yh#)hr2)P=YlY{Yse#2"
        "=d)5oMt|}Wz&BhJa?<LG+)oP1-IIL)tm&8!3Ye=<{6AQw&NH;%TTb&@7mp;KMS$=9u6jsXbTty5b({-np@JjS>HBgB6=>H#C"
        ")v7a$V3v;%N?${M{%*$t=qNhH8x&HI>CxA|LKHBtXQPVR~6^^Qtbtd~^7`!_z$JlFvoS`4*(oRT}mUW>lOw+ni1O^*}Fv|0L"
        ";*Lh$dArBbK}b0L#Hb_J=g-V#m3t*Mm>r{wCn$U=U~<!mqcm?&g5B|Jb9Z|3LMoBRenz%?bU_HW(xB%m)}eJ~@hX#6=QxVkh"
        "9V$O}x?&`nLF*r>>azK_%IF9LU88DI%h?%2RPeVN<uAhi--AAM;*W4K|_pJNCF_lx)E|;V~+xIM|tSDj}wa(xC0zW>{K?HYC"
        "S$Cg)m~onb(Bp!J%9ygNs<s+uWgeEi<zf|slo*pk@DceWWw$9i!u9!FF5v(hL$*f?a@T%Za`)oHlsD!;afXh93o~BBo-`Zw>"
        "8aY)sZ`9nb(ZF7>U*F{MA=3<dbvH@VdF=ex7tCvu2=9FHeF*pcTx|<dm<=1@uR5#00000`Q&sTi%&GT00I35z$gF!<kAYIvB"
        "YQl0ssI200dcD"
    ),
    "ptt": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXuu3Z2CZcuO*dZTdmLy6O+a=^magnI}rjegMW{MWzT^Xs$unyF5EImU0~MV8hG("
        "DwL|cZnIpd?<3*##{d9$Rf$~o7ajkJOH5<jIyr~gIoY(y@j2Y)6}c^Q9WpbP5r#XaLe;g>TP2)YJvvf%s2Iq+L6sAkJLZPDe"
        "#m;8F5tWA{964MgX%**yr&OC56#+D0;^e4dhyFx)Fb9h5cWjtE1};fvj;j_sY1vH=PxZrzuX8R9O^qGn$sqxGsiY@6IHhDW;"
        "5oH(Mns>kw+jos@_2$r)xW-Kco-N*zMj0Jq(I4s+x{ph_qE^rz6vkrK^!Rm^_rd_mw;7w?#Q>~XzQ)EENO-{q$4kr+HBp7B_"
        "*uLQx|LSaNqUbnEcSTU#yvp>XvUGo0x*4$hL@dsORiCNWZEaxHq3cy`UJW#yDTCHx3IBOUzE3yUb@UmpBm2OWt-EZq=(CwsE"
        "<Fu3<q=om*wyy%QmNSIXF;)AXPwt7c`}aSu(l9A|8lrql2g}A*#2T`nVLYN)IRtqalHQeHN6sciYn?Ha@|N-h@mhpkIsaO=&"
        "<Obi3TSft<&?4X(se@?TF!D`EeP7IwGemTohYgJizElqQal!a+RhsDnm2)J1T`knk$We>wQa~-gO_~<>nZJ?kuN#bn^lzI@#"
        "+fzT4Lh;WL$)MZt*xpv6<H84I1s#V^ynBzIz|WZs}ZAm6=24N!^O&Tmq<DenZ5mXq(QVkh-_ReNx)-K1Z`009#{oo<qz%3U4"
        "NnnfxFH-0Ce*4L<^sX<i7P3alZ7x+xYqRuxg?oi7jTuV5d=*>4*o{t;tE#9%AvrqexLa<`k{CP5|y{Bd8AUDnP@0D18#S@Mm"
        "`UKf43oAowS<6tyapRZ3}z5?ukce(lapjsVssP8Njs-V?#ffGza5D6wk85c3kp!UKAC64J~{MIxQ00_Rt8|I&fJ#3J!IMfo>"
        ")zw>5ZOTx|g{9tf_>=3KGg8mo3N=)E+Fc%>HNR=fy`;(!CUUI-S3h%5%@?#8w>z5Q*p_m<xD(yUSspjk&L(afz`dPYSI4GLd"
        "Ap9IzB2SsnlyHfalnW%cvnf=ZN?_6?wZ|^BJl&0f%TlYY;yjXy3b@cC7qCDy`Lf<C}p$c96>_=A<LgeJhJPaAOpnXUKbU6zP"
        "n2?P&zMOa^eFh6~GluC=$lHB6V*G3!m9eS6s_BK;>>!Eg(LOcgDu(7=4%5jXBy_3SGM+#2iJz=8gjQy!3qzL5|1&CqKs_u@F"
        "rrhR7c0Se7GdNcR)p<M!&04+R<@;Tn#sEG`dUa?P3Jhs<Tbwbcao&$pNNvZvm~;<%9c4cE~GWJdRO9KCm-wD)xWhUC%!r})+"
        ")YIWK}Gp{rV{X8{SfXZw!8ngcvSMkH-$~(XdEa4Y|;(ZO^%C^&Fxcn+cVS*-R=*C-umv`FR0lql(V4cGLZV25q>e>sUl=nYn"
        "9P7=CnReolI@4S~={&V!##eiHIQ4GKsoVXX!vm(O`dM5?viWqM_p%{D^bQ;{mIhuuHRTbVnxI9T$v&bbx;`Qx<NOQSZ#;hh0"
        "0000#>+Wp9O%z000GJgz$gF!AaW%>vBYQl0ssI200dcD"
    ),
    "readme": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXs?_B@@Zc#HJPw(ivRlZH&WrO{7f(q6$R3~oUeO;8$JEA%W$-7|8S9!`OqDa`|f"
        ";+@0Ah1o?qJ696v}{p%oc>Wa$)4YU@=zi?hYL2*MseB62Vv-vHOlcQL|g-Of`g`!l2s4ifq-doUEVb!L&Jv8E|4L%nUCfCDi"
        "i_wKi^W9yi_vPaVfv%E{XR?#nM8726NYvZo&<JG{5(M3cq6O>%Ew4sXa@n?gicR?rmExEF9D_9goSU`{^HOlTc4q>NLD}iNL"
        "oA%c1MXo)*YCaoL^s-hU5O>xO2X-B^ELs0!qNO98*MN6|*af9;2k1kVGCnch)RkMj6;rM2oQlw**F6E|iB3kZ8bh>vZe15z1"
        "WXENO3v`JxdbW1lrfcZp|+s{Ed!fO=`UsKd328qs;U6Rw@D;x>+ARUF2(BQd9l0Fsu_YjA%d0AKxV-FY75k`}=wXzC<X!DnV"
        "=~Q8-ZF2RC191hST(E&iacAD+rsut_mw7cKrpec~zt26HFMta|nV_b>VYO%gqV^1*SXz9|4lU1_(gkA-Ps-Ik5mLm4R$$<9s"
        "HHc_f@QZJ&l_^0lD8*qOCZRorLq1pk5hc>DQnnl>~B`u5dlwm3SHnbHuG_0?iVcl+DqmkQ0f9$O}*q+n6m*)cghe*YdP5Kg%"
        "01fma`67pu#X@BqOc21WG%#2{~&qkT_0WBSs`;UxQ{PnF#+%-X%|=Q*e0iwb#qJ+DLU&;}aiw7au{=WNi5@J#$!k{`J93VKk"
        "ql&YsvIsS8Wbnu2>RHG9q2QHpsEQk9wZa+e}5b@^Hv;s_bFa866h3~O*otaUPiZpcKZ0)B4V7gIa7zXjo&g+k~*pw5pmCCj|"
        "A_ODW8+53a62wNp>z<r`<L4(?tov*S0LLy<e0-i?_mN3qhC)R{mWXK{e{ClHIbJdA#CZ+@X<Nd44-or(={u6*aF05Gct+<h^"
        "D?a)vvC>veCL2A-cmMzZ^IZ=B4mO5i00D~zz$gF!I6QH9vBYQl0ssI200dcD"
    ),
    "settings": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXtk6i!&Zc?liswW4dVm3YVoGT0O>NK?9y%4j4ng1J%z=5Y-1eS;`y(0g2@wkH(a"
        "oH$4gDh~-wifGSBp<Ht#;vf)z^IPx6|~u(h;(FG|9ID2@ibc(U!$$Fr-WbNZBCQVI1AZ0CG0akk^Y(mOU`0WS>4a5pv5)B#F"
        "&)Q(r)pfK*M0)nD`<Lj(d9F+E`L=ExD1LJ8&CbrUsS0Cj#!_%RuhkBrXm<a_6bOL|T~i=5!Vg7Nt*@$C&D5FpWGEpMGVsCMh"
        "W&756zGm{^QJe7C|pK^-z?^s4902ig2#p2;-)p*prp>{BosLcq&y+s^%BQ}gtkRJw&KQVW$<WF*&H0@x@7pfd{l+h?tF`5{w"
        "x)r?K~81WD4i!Z{=71Y}Vy5#mN_mg*oUi6|wjhw{eC1)`eE0nCO`mxWRcY3lN4T0byyk1r=1#B`F=w=ur6TMWp6iIJBTPK|z"
        "t=0)QXO{)(YG1H);<$jsg<v+h@V8!9Ps1dI{O?S?0%F!Wxww2`<FJ-g8T73sd4w#UQeUf5f=COa6Om_fE+>4~^h*bPtCt2cc"
        "i9Ae))#N3e`m(Xf>c(*G!P%-%Qd~XSI()u$iV*<tql^AA4lP;j%Z&joYPBQ*w)1PhCHJ+_BR~AIW_n+_40z106{bg;u4lC;6"
        "Y`S;r2U{#Lxe4oWJd3i9Fqn+YxqhzLo$MGUezoz@Dt7((@HZwnDKTb)JY_{VeTNXL>P6;Ln%$3f3B^7>A7O{;TEfqnD;c%mY"
        "}U#0~8XMr35{Hw;iF1Cz+Gd`2p@=`-F=wAROaH(d|Xl9rV&xBsc0Ot+>%pEAkfC=t?bLls8Kbj3n4vSKodD9-K~_A^uo9oYz"
        "XZZcYxZMg$4Sz0_)SK9*0;MBJCTYgV(T-c7bl(mc}_>lMVT<eu-)VIIELBHdLEC6QEBuvuprIE-AxyUw1g$_*iT#5o^k*i33"
        "#f1A-@b2D)ou`_6j2j3l4I}v4?TMdKkq$9SO4_r4zqs&m-77F4E$+NZ%7*u7=Wf;gHy^3-7yxL`!5}g4?DI||om5U<Xf54c9"
        "4-NfEwyv%B|A>%ReMUXs8iBf>D20^8h%Kf53MYIxl2$PFjN<|Z6xGnzli^f8SjT6z5)gq!1KhI8J1`Jg_~=yMXr=#@zwJ1H6"
        "mK)Dx^w#)<QRxd8<ckHI|hP00000tp1MZ;Ab`=00FB9z$gF!z7V}avBYQl0ssI200dcD"
    ),
    "spectrogram": (
        "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;1oXtQ(XW6Zc!55f_))BXi(i-!H+s}S(H<6Pjbh^qG>WKd1mauXf_sb%yq8R)C%|cV"
        "3=7u4QUxYDdj5;4g`!1%z}>ywB3f$FTy!t+18Q6s4|ucP6tPUU@qqQir%={Df4_!mN3;RsYYO;&9WY)=|aG*&g-ahU5)D@XB"
        "7a!8BcRn$MDA-2Lk$RFtA-g(G$4T_Tf<!<(ZAcOpKa3z3-|4=sVw0b+`LB8Uo=gI$5^mVw2IyBupqw4<S;x8<;aiBLw4s);!"
        "qm#5IWbc{%=LGFc7K`b*{qK9g&r<yjsVz|SgpcN1)JZ=!?Sx{}9W6EE?jv2PaK&8jhXjpVj!A4Cp4xMjL`r6ZhB9f@%o!lzF"
        "sg^{aoV6&3#a8V2G6nBTnXBii3k8%J<3<7NWNZJs!YyWjX9eZo9&|H}c*oqF)8R%yzr>k<5oZ(QKw{D&b0}l&HQ6e<E6?iCV"
        "Tm;(9e0rrD>EH<oTG|#QGOy2o&EtJ7MiGwcDLr=l(_fx7qqr4pN&S(x=+++_q*;kBZsFAOEwCsuO+rWO(VQP)u{_m9+@`3@$"
        "0OvaJIlqr&=r}?(H~k1l-O8`%poV!ZJG-09HG%;j9oHdiZ5_1Gua0oleO?KV(G%hDVE32j)V98o^IVg!gX>UuDS5wqaM07P7"
        "g*~Yihy^kg7Z48pc7$K{(AxbWs10>`z3)9RDx_yac(LM)Z+wZliqJnAu)URdpzm@zb_bzdu0hV+%-41ZPxxelgT*2Ght8NzT"
        "ViiJ{XNn{=bzmPjT-)zxfk0{>FU+GsPO4mK{;fH^hG+;OY?Ml9GMezX<tx&}#Q&Z(an8q70*yK~asMq7eafe_JzY|*$qqGc{"
        "X42j=*+>D{3D=Ja70z$HQFFp6HL+B3h*LWy=Lnl8k>Ii|UqWNZS?aUlg7i_x@Tzs<?kGA(S6$RY0TooED1|iPN?Ny9VncCT?"
        "^NYHLSb|tLqTe5C%|g}LvD)s4n4LTIXAn&7L?5RME51{iwGrZfh0MU{Ro>7~YFf<>>i*HN8ZkQUn%R=h6X7^XfmjpYxxBVs>"
        "6elF<$Y>x{I|BxP3=5LK8V1#`TaNk6e0MV(e6bZ!9}3B6#xJLjjX|viQ36X00Hj?z$gF!ba52xvBYQl0ssI200dcD"
    ),
}


if __name__ == "__main__":
    sys.exit(main(sys.argv))
