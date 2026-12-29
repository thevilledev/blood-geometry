# geocli

A small command-line program that uses the `incantation.triangulation` package directly from Blood: no C layer and
no Python. It depends on `incantation.triangulation` with `caps: []`, so the geometry code can touch nothing on the
machine; only `geocli` itself may read files and standard input.

```sh
make deps
blood build geocli.main -o build/geocli   # from the repository root
printf '0 0\n4 0\n4 3\n0 3\n2 1\n' | build/geocli hull
printf '0 0\n4 0\n4 3\n0 3\n2 1\n' | build/geocli delaunay
```

`hull` prints one corner per line as `index x y`, counter-clockwise. `delaunay` prints one
triangle per line as three point indices.
