# -*- coding: utf-8 -*-
"""Legende du schema d'architecture en un seul PNG transparent, texte inclus,
rendu a haute resolution pour rester net dans Canva."""
from PIL import Image, ImageDraw, ImageFont

DST = 'figures_v2/schemas/canva_kit/'
ENCRE = (18, 20, 23, 255)
SECOND = (107, 102, 118, 255)
VIOLET = (91, 63, 184, 255)
AMBRE = (185, 114, 15, 255)
BLANC = (255, 255, 255, 255)

F = 'C:/Windows/Fonts/'
titre = ImageFont.truetype(F + 'seguisb.ttf', 56)
texte = ImageFont.truetype(F + 'segoeui.ttf', 44)
chip_f = ImageFont.truetype(F + 'seguisb.ttf', 38)

H = 200
image = Image.new('RGBA', (4200, H), (0, 0, 0, 0))
d = ImageDraw.Draw(image)


def picto(nom, x, h):
    p = Image.open(DST + nom).convert('RGBA')
    l = int(p.size[0] * h / p.size[1])
    p = p.resize((l, h), Image.LANCZOS)
    image.paste(p, (x, (H - h) // 2), p)
    return l


x = 10
d.text((x, H // 2), 'Légende', font=titre, fill=ENCRE, anchor='lm')
x += int(d.textlength('Légende', font=titre)) + 90

elements = [('05b_picto_convnext_v2.png', 104, 'extracteur entraîné'),
            ('08b_picto_uni_v2.png', 104, 'encodeur gelé'),
            ('06b_picto_representation_v2.png', 92, 'représentation')]
for nom, h, libelle in elements:
    x += picto(nom, x, h) + 34
    d.text((x, H // 2), libelle, font=texte, fill=SECOND, anchor='lm')
    x += int(d.textlength(libelle, font=texte)) + 110

# agregateur : pastille violette
l = int(d.textlength('AGRÉGATEUR', font=chip_f)) + 60
d.rounded_rectangle([x, H // 2 - 38, x + l, H // 2 + 38], radius=38, fill=VIOLET)
d.text((x + l // 2, H // 2), 'AGRÉGATEUR', font=chip_f, fill=BLANC, anchor='mm')
x += l + 110

x += picto('07b_picto_prediction_v2.png', x, 80) + 34
d.text((x, H // 2), 'prédiction', font=texte, fill=SECOND, anchor='lm')
x += int(d.textlength('prédiction', font=texte)) + 110

d.rounded_rectangle([x, H // 2 - 32, x + 22, H // 2 + 32], radius=11, fill=AMBRE)
x += 22 + 34
d.text((x, H // 2), 'limite déclarée', font=texte, fill=SECOND, anchor='lm')
x += int(d.textlength('limite déclarée', font=texte)) + 20

image.crop((0, 0, x, H)).save(DST + '15_legende.png')
apercu = Image.new('RGB', (x, H), (242, 242, 242))
apercu.paste(image.crop((0, 0, x, H)), (0, 0), image.crop((0, 0, x, H)))
apercu.save(DST + '_controle_legende.png')
print('legende :', x, 'x', H)
