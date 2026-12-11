import unittest

import numpy as np
import numpy.testing as nt

from machinevisiontoolbox.base import (
    draw_box,
    draw_circle,
    draw_labelbox,
    draw_line,
    draw_point,
    idisp,
    plot_labelbox,
)


class TestBlobs(unittest.TestCase):
    def test_draw_line(self):
        # test outline box draws properly
        img = np.zeros((1000, 1000), dtype="uint8")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color=100, thickness=1)
        v, u = np.argwhere(img == 100).T
        self.assertEqual(len(u), 501)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 600)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 200)
        nt.assert_array_equal(img[200, 100:601], 100)

        img = np.zeros((1000, 1000), dtype="uint8")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color=100, thickness=3)
        v, u = np.argwhere(img == 100).T
        self.assertEqual(len(u), 2513)
        self.assertEqual(u.min(), 98)
        self.assertEqual(u.max(), 602)
        self.assertEqual(v.min(), 198)
        self.assertEqual(v.max(), 202)
        nt.assert_array_equal(img[200, 100:601], 100)

        img = np.zeros((1000, 1000, 3), dtype="uint8")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color=100, thickness=1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(len(u), 501)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 600)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 200)
        nt.assert_array_equal(img[200, 100:601, 0], 100)
        nt.assert_array_equal(img[200, 100:601, 1], 100)
        nt.assert_array_equal(img[200, 100:601, 2], 100)

        img = np.zeros((1000, 1000, 3), dtype="uint8")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color="red", thickness=1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(len(u), 501)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 600)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 200)
        nt.assert_array_equal(img[200, 100:601, 0], 255)
        nt.assert_array_equal(img[200, 100:601, 1], 0)
        nt.assert_array_equal(img[200, 100:601, 2], 0)

        img = np.zeros((1000, 1000, 3), dtype="float32")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color="red", thickness=1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(len(u), 501)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 600)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 200)
        nt.assert_array_equal(img[200, 100:601, 0], 1.0)
        nt.assert_array_equal(img[200, 100:601, 1], 0)
        nt.assert_array_equal(img[200, 100:601, 2], 0)

    def test_draw_box(self):
        # test outline box draws properly
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_box(img, lrbt=[100, 400, 500, 200], color=100, thickness=1)
        v, u = np.argwhere(img == 100).T
        self.assertEqual(len(u), 1200)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 400)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 500)
        self.assertEqual(img[200, 100], 100)  # top left
        self.assertEqual(img[500, 400], 100)  # bottom right
        nt.assert_array_equal(img[201:500, 101:40], 0)  # middle is black

        # test filled box draws properly
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_box(img, lrbt=[100, 400, 500, 200], color=100, thickness=-1)
        v, u = np.argwhere(img == 100).T
        self.assertEqual(len(u), 301**2)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 400)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 500)
        nt.assert_array_equal(img[200:501, 100:401], 100)

        # test filled color box draws properly
        img = np.zeros((1000, 1000, 3), dtype="uint8")
        draw_box(img, lrbt=[100, 400, 500, 200], color="red", thickness=-1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 400)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 500)
        nt.assert_array_equal(img[200:501, 100:401, 0], 255)
        nt.assert_array_equal(img[200:501, 100:401, 1], 0)
        nt.assert_array_equal(img[200:501, 100:401, 2], 0)

        # test filled float color box draws properly
        img = np.zeros((1000, 1000, 3), dtype="float32")
        draw_box(img, lrbt=[100, 400, 500, 200], color="red", thickness=-1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 400)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 500)
        nt.assert_array_equal(img[200:501, 100:401, 0], 1.0)
        nt.assert_array_equal(img[200:501, 100:401, 1], 0.0)
        nt.assert_array_equal(img[200:501, 100:401, 2], 0.0)

        img = np.zeros((1000, 1000), dtype="uint8")
        draw_box(img, lrbt=[100, 400, 500, 200], color=100, thickness=-1)
        draw_box(img, lrbt=[500, 800, 500, 200], color=150, thickness=-1)
        draw_box(img, lrbt=[100, 400, 900, 600], color=200, thickness=-1)
        draw_box(img, lrbt=[500, 800, 900, 600], color=250, thickness=-1)

        self.assertEqual(img[200, 100], 100)
        self.assertEqual(img[200, 500], 150)
        self.assertEqual(img[600, 100], 200)
        self.assertEqual(img[600, 500], 250)

        img = np.zeros((1000, 1000, 3), dtype="uint8")
        draw_box(img, lrbt=[100, 400, 400, 100], color="red", thickness=-1)
        draw_box(img, lrbt=[500, 800, 400, 100], color="green", thickness=-1)
        draw_box(img, lrbt=[100, 400, 800, 500], color="blue", thickness=-1)
        draw_box(img, lrbt=[500, 800, 800, 500], color="white", thickness=-1)

        nt.assert_array_equal(img[200, 100], [255, 0, 0])
        nt.assert_array_equal(img[200, 500], [0, 128, 0])
        nt.assert_array_equal(img[600, 100], [0, 0, 255])
        nt.assert_array_equal(img[600, 500], [255, 255, 255])

        img = np.zeros((1000, 1000, 3), dtype="float32")
        draw_box(img, lrbt=[100, 400, 400, 100], color="red", thickness=-1)
        draw_box(img, lrbt=[500, 800, 400, 100], color="green", thickness=-1)
        draw_box(img, lrbt=[100, 400, 800, 500], color="blue", thickness=-1)
        draw_box(img, lrbt=[500, 800, 800, 500], color="white", thickness=-1)

        nt.assert_array_equal(img[200, 100], [1.0, 0, 0])
        nt.assert_array_almost_equal(img[200, 500], [0, 0.5, 0], decimal=2)
        nt.assert_array_equal(img[600, 100], [0, 0, 1.0])
        nt.assert_array_equal(img[600, 500], [1.0, 1.0, 1.0])

    def test_draw_box_image_y_convention(self):
        # Image coordinates: u increases right, v increases downwards, so
        # top <= bottom. Every equivalent specification of the box covering
        # u in [100, 250] and v in [100, 300] must draw the exact same region.
        specs = [
            {"lt": (100, 100), "wh": (150, 200)},
            {"lb": (100, 300), "wh": (150, 200)},
            {"rt": (250, 100), "wh": (150, 200)},
            {"rb": (250, 300), "wh": (150, 200)},
            {"lt": (100, 100), "rb": (250, 300)},
            {"lb": (100, 300), "rt": (250, 100)},
            {"ltrb": [100, 100, 250, 300]},
            {"lbrt": [100, 300, 250, 100]},
            {"lrbt": [100, 250, 300, 100]},
            {"lbwh": [100, 300, 150, 200]},
            {"centre": (175, 200), "wh": (150, 200)},
            {"center": (175, 200), "wh": (150, 200)},
            {"l": 100, "r": 250, "t": 100, "b": 300},
        ]

        for kwargs in specs:
            with self.subTest(**kwargs):
                img = np.zeros((500, 500), dtype="uint8")
                lt, rb = draw_box(img, color=100, thickness=-1, **kwargs)
                self.assertEqual(lt, (100, 100))
                self.assertEqual(rb, (250, 300))
                v, u = np.argwhere(img == 100).T
                self.assertEqual(u.min(), 100)
                self.assertEqual(u.max(), 250)
                self.assertEqual(v.min(), 100)
                self.assertEqual(v.max(), 300)
                nt.assert_array_equal(img[100:301, 100:251], 100)

        # Inverted vertical bounds (top > bottom) must raise ValueError.
        img = np.zeros((500, 500), dtype="uint8")
        for bad_kwargs in [
            {"lt": (100, 300), "rb": (250, 100)},
            {"lb": (100, 100), "rt": (250, 300)},
            {"ltrb": [100, 300, 250, 100]},
            {"lbrt": [100, 100, 250, 300]},
            {"lrbt": [100, 250, 100, 300]},
        ]:
            with self.subTest(bad=bad_kwargs):
                with self.assertRaisesRegex(ValueError, "top must be less than bottom"):
                    draw_box(img, color=100, **bad_kwargs)

        with self.assertRaisesRegex(ValueError, "left must be less than right"):
            draw_box(img, ltrb=[250, 100, 100, 300], color=100)

    def test_draw_circle(self):
        # test outline circle
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_circle(img, centre=(200, 300), radius=100, color=200, thickness=1)
        v, u = np.argwhere(img == 200).T
        self.assertEqual(len(u), 564)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 300)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 400)
        self.assertEqual(img[300, 100], 200)  # left
        self.assertEqual(img[300, 300], 200)  # right
        self.assertEqual(img[200, 200], 200)  # top
        self.assertEqual(img[400, 200], 200)  # bottom

        # test filled circle draws properly
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_circle(img, centre=(200, 300), radius=100, color=200, thickness=-1)
        v, u = np.argwhere(img == 200).T
        self.assertEqual(len(u), 31417)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 300)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 400)
        self.assertEqual(img[300, 100], 200)  # left
        self.assertEqual(img[300, 300], 200)  # right
        self.assertEqual(img[200, 200], 200)  # top
        self.assertEqual(img[400, 200], 200)  # bottom
        self.assertEqual(img[300, 200], 200)  # centre

        img = np.zeros((1000, 1000, 3), dtype="uint8")
        draw_circle(img, centre=(200, 300), radius=100, color="red", thickness=-1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 300)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 400)
        nt.assert_array_equal(img[300, 100], [255, 0, 0])  # left
        nt.assert_array_equal(img[300, 300], [255, 0, 0])  # right
        nt.assert_array_equal(img[200, 200], [255, 0, 0])  # top
        nt.assert_array_equal(img[400, 200], [255, 0, 0])  # bottom
        nt.assert_array_equal(img[300, 200], [255, 0, 0])  # centre

        img = np.zeros((1000, 1000, 3), dtype="float32")
        draw_circle(img, centre=(200, 300), radius=100, color="red", thickness=-1)
        v, u = np.argwhere(img[:, :, 0] > 0).T
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 300)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 400)
        nt.assert_array_equal(img[300, 100], [1.0, 0, 0])  # left
        nt.assert_array_equal(img[300, 300], [1.0, 0, 0])  # right
        nt.assert_array_equal(img[200, 200], [1.0, 0, 0])  # top
        nt.assert_array_equal(img[400, 200], [1.0, 0, 0])  # bottom
        nt.assert_array_equal(img[300, 200], [1.0, 0, 0])  # centre

    def test_draw_labelbox(self):
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_labelbox(
            img,
            "Topleft",
            lrbt=[100, 400, 400, 100],
            textcolor=0,
            labelcolor=100,
            color=200,
            thickness=2,
            fontsize=1,
            position="topleft",
        )
        # Label background for topleft sits immediately above top edge (v < 100).
        label_v, _ = np.argwhere(img == 100).T
        self.assertLess(label_v.min(), 100)
        self.assertEqual(label_v.max(), 100)

        draw_labelbox(
            img,
            "Topright",
            lrbt=[500, 800, 400, 100],
            textcolor=0,
            labelcolor=100,
            color=200,
            thickness=2,
            fontsize=1,
            position="topright",
        )
        draw_labelbox(
            img,
            "Bottomleft",
            lrbt=[100, 400, 800, 500],
            textcolor=0,
            labelcolor=100,
            color=200,
            thickness=2,
            fontsize=1,
            position="bottomleft",
        )
        # Label background for bottomleft sits immediately below bottom edge (v > 800).
        bottom_label_v, _ = np.argwhere(img[801:, 100:400] == 100).T
        self.assertGreater(len(bottom_label_v), 0)

        draw_labelbox(
            img,
            "Bottomright",
            lrbt=[500, 800, 800, 500],
            textcolor=0,
            labelcolor=100,
            color=200,
            thickness=2,
            fontsize=1,
            position="bottomright",
        )

    def test_plot_labelbox(self):
        img = np.zeros((1000, 1000), dtype="uint8")
        idisp(img)
        plot_labelbox(
            "Topleft",
            lrbt=[100, 400, 100, 400],
            textcolor="red",
            labelcolor="blue",
            color="yellow",
            linewidth=2,
            position="topleft",
        )
        plot_labelbox(
            "Topright",
            lrbt=[500, 800, 100, 400],
            textcolor="red",
            labelcolor="blue",
            color="yellow",
            linewidth=2,
            position="topright",
        )
        plot_labelbox(
            "Bottomleft",
            lrbt=[100, 400, 500, 800],
            textcolor="red",
            labelcolor="blue",
            color="yellow",
            linewidth=2,
            position="bottomleft",
        )
        plot_labelbox(
            "Bottomright",
            lrbt=[500, 800, 500, 800],
            textcolor="red",
            labelcolor="blue",
            color="yellow",
            linewidth=2,
            position="bottomright",
        )
        plot_labelbox(
            "Middle",
            lrbt=[400, 600, 400, 600],
            textcolor="red",
            labelcolor="blue",
            fmt="y--",
            position="bottomright",
        )

    def test_draw_point(self):
        img = np.zeros((1000, 1000), dtype="uint8")
        draw_point(img, (100, 200), color=100, fontheight=20)
        v, u = np.argwhere(img == 100).T
        # OpenCV 4/5 compat: the default '+' marker is itself rendered via
        # cv2.putText, and OpenCV 5's FONT_HERSHEY_* glyphs come from a
        # different embedded font, so the exact rendered pixel count isn't
        # stable across versions -- assert shape, not an exact count.
        self.assertGreater(len(u), 10)
        self.assertTrue(abs(u.mean() - 100) < 2)
        self.assertTrue(abs(v.mean() - 200) < 2)
        self.assertEqual(img[200, 100], 100)

        img = np.zeros((1000, 1000), dtype="uint8")
        draw_point(img, (100, 200), text="Hello", color=100, fontheight=20)
        v, u = np.argwhere(img == 100).T
        self.assertGreater(len(u), 10)
        self.assertEqual(img[200, 100], 100)

        img = np.zeros((1000, 1000), dtype="uint8")
        draw_point(
            img,
            [
                (100, 200),
                (200, 300),
                (300, 400),
                (400, 500),
                (500, 600),
            ],
            text="#{0}",
            color=100,
            fontheight=20,
        )

        img = np.zeros((1000, 1000), dtype="uint8")
        draw_point(
            img,
            [
                (100, 200),
                (200, 300),
                (300, 400),
                (400, 500),
                (500, 600),
            ],
            text=["dasher", "dancer", "prancer", "vixen", "comet"],
            color=100,
            fontheight=20,
        )
        pass

    def test_draw_text(self):
        # test outline box draws properly
        img = np.zeros((1000, 1000), dtype="uint8")
        # horizontal line x=100-600, y=200
        draw_line(img, (100, 200), (600, 200), color=100, thickness=1)
        v, u = np.argwhere(img == 100).T
        self.assertEqual(len(u), 501)
        self.assertEqual(u.min(), 100)
        self.assertEqual(u.max(), 600)
        self.assertEqual(v.min(), 200)
        self.assertEqual(v.max(), 200)
        nt.assert_array_equal(img[200, 100:601], 100)


# ------------------------------------------------------------------------ #
if __name__ == "__main__":
    unittest.main()
