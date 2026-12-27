"""Print the two TikZ panels of Figure 6 for inclusion in a LaTeX figure*."""
from sensitivity import weights


def render():
    series, _, selected, _ = weights()
    bars = [r for r in series if r["panel"] == "a"]
    comparisons = [r for r in series if r["panel"] == "b"]
    best = comparisons[0]["top30_hits"]
    n = comparisons[0]["combinations"]
    print(r"""\definecolor{hitblue}{HTML}{226580}
\definecolor{hitwarm}{HTML}{AD4929}
\definecolor{hittie}{HTML}{DEE6EB}
\begin{tikzpicture}[x=1pt,y=1pt,font=\normalfont\small,inner sep=0pt]
\node[anchor=west] at (0,158) {\textbf{a}\enspace Distribution of Top-30 hits};
\node[anchor=west] at (246,158) {\textbf{b}\enspace Performance at earlier ranks};
\node[anchor=west] at (0,138) {Number of combinations};
\node[anchor=west] at (246,138) {Selected setting vs. 42 settings with 243 Top-30 hits};
\foreach \y in {0,100,200,300,400}{
\draw[black!13] (22,{43+0.19*\y}) -- (220,{43+0.19*\y});
\node[anchor=east] at (18,{43+0.19*\y}) {\y};}""".replace("42 settings", f"{n} settings").replace("243 Top", f"{best} Top"))
    for i, row in enumerate(bars):
        x, h, count = 41 + i * 40, row["top30_hits"], row["combinations"]
        y = 43 + count * 0.19
        fill, label = ("hitwarm", "hitwarm") if h == selected else ("hitblue", "black")
        print(rf"\fill[{fill}] ({x-12},43) rectangle ({x+12},{y:g});")
        print(rf"\node at ({x},{y+7:g}) {{{count}}};")
        print(rf"\node[{label}] at ({x},33) {{{h}}};")
    print(r"""\draw[black!65] (22,43)--(220,43);
\node at (121,16) {Top-30 hits};
\node[anchor=east,hitwarm] at (220,138) {Selected setting: 242 hits};""".replace("242 hits", f"{selected} hits"))
    for i, row in enumerate(comparisons):
        y, x = 114 - i * 17, 287
        print(rf"\node[anchor=east] at (281,{y}) {{Top-{row['rank_cutoff']}}};")
        for field, fill, label in (("more_hits", "hitwarm", "white"),
                                   ("equal_hits", "hittie", "black"),
                                   ("fewer_hits", "hitblue", "white")):
            count = row[field]
            if count:
                end = x + count * 197.4 / n
                print(rf"\fill[{fill}] ({x:g},{y-6.6:g}) rectangle ({end:g},{y+6.6:g});")
                print(rf"\node[{label}] at ({(x+end)/2:g},{y}) {{{count}}};")
                x = end
    print(r"""\foreach \x/\col/\txt in {287/hitwarm/More hits,353/hittie/Equal hits,423/hitblue/Fewer hits}{
\fill[\col] (\x,12) rectangle ++(9,8);
\node[anchor=west] at ({\x+13},16) {\txt};}
\end{tikzpicture}""")


if __name__ == "__main__":
    render()
