export FONTCONFIG_FILE="$PWD/build/fontmap.conf"
fontdir="$(dirname "$(env -u FONTCONFIG_FILE fc-match -f '%{file}' 'PingFang SC')")"
cat > "$FONTCONFIG_FILE" <<XML
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
 <dir>$fontdir</dir>
 <cachedir>$PWD/build/fontcache</cachedir>
 <alias><family>sans-serif</family><prefer><family>PingFang SC</family></prefer></alias>
 <alias><family>serif</family><prefer><family>PingFang SC</family></prefer></alias>
 <alias><family>monospace</family><prefer><family>PingFang SC</family></prefer></alias>
</fontconfig>
XML
