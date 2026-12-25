#!/usr/bin/env bash
# Replace the libellc.so of the installed ellc 1.8.11 with one built for this machine.
#
# The ellc 1.8.11 source package on PyPI ships a macOS libellc.so and does not
# compile its Fortran on install, so on Linux `import ellc` fails with
# "invalid ELF header". This compiles the sources from that same package.
#
# Usage: scripts/build_ellc.sh [python]    (default: .venv/bin/python; needs gfortran)
set -euo pipefail

PYTHON="${1:-.venv/bin/python}"
VERSION="1.8.11"
SHA256="e7755f29496067eb16f00ec2ad4fffb80c51ac1599afbc0a27f3ef8c46e33056"
URL="https://files.pythonhosted.org/packages/d1/f8/7fc7f1efa82e47ccdfce7a97f7714afc6d6f0dd5c9a998b33e35eba10e29/ellc-${VERSION}.tar.gz"

installed="$("$PYTHON" -c 'from importlib.metadata import version; print(version("ellc"))')"
if [[ "$installed" != "$VERSION" ]]; then
    echo "ellc $installed is installed, but this script only fixes $VERSION" >&2
    exit 1
fi
package_dir="$("$PYTHON" -c 'from importlib.util import find_spec; print(find_spec("ellc").submodule_search_locations[0])')"

build_dir="$(mktemp -d)"
trap 'rm -rf "$build_dir"' EXIT
curl -fsSL "$URL" -o "$build_dir/ellc.tar.gz"
echo "$SHA256  $build_dir/ellc.tar.gz" | sha256sum --check --quiet
tar -xzf "$build_dir/ellc.tar.gz" -C "$build_dir"

# Listed in module dependency order.
cd "$build_dir/ellc-$VERSION/f_src"
gfortran -O2 -fPIC -shared -o "$build_dir/libellc.so" \
    constants.f90 utils.f90 solve_real_poly.f90 gauss_legendre.f90 \
    coords.f90 ellipse.f90 spots.f90 stellar.f90 ellc.f90
# Write a new file instead of truncating one that uv may have hard-linked to its cache.
install -m 755 "$build_dir/libellc.so" "$package_dir/libellc.so.new"
mv "$package_dir/libellc.so.new" "$package_dir/libellc.so"
echo "Built $package_dir/libellc.so"
