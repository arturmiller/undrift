"""A square on the screen of the computer, seen by the camera of the phone.

One picture tells where the camera is, seen from the square, if the size of the square and the
angle of the lens are known. Both are only roughly known, so undrift learns them.
"""

import cv2
import numpy as np

from undrift import Learned
from undrift.sensors import Sensor

NUMBER = 23
_BOOK = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CELLS = 6  # black border included
FOCAL = 0.77  # length of the lens divided by the longer side of the picture, usual for phones
DELAY = 0.08  # seconds from the light to the page, about
LENS = (0.055, -0.02, 0.0)  # at the top of the phone, to the right

# The camera looks out of the back. Columns: right, down and ahead in the picture, as
# forward (top edge), left and up (out of the screen) of the phone
BACK = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# The browser may turn the picture when the phone is turned
TURNS = [
    np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))
]


class Marker(Sensor):
    """The middle of the square in metres, then its directions to the right and up. All as the
    camera sees them. Knows nothing until :meth:`put` says where the square is."""

    dim = 9
    noise = (0.02, 0.02, 0.04) + 6 * (0.1,)
    learns = {
        "place": Learned((0.15,) * 3),  # metres
        "turn": Learned((0.15,) * 3),  # radians
        "size": Learned(0.1),  # 0.1: it is 10 % larger than thought
        "lens": Learned(0.08),
        "delay": Learned(0.04),  # seconds
    }

    def __init__(self, topic):
        super().__init__(topic, at=LENS)
        self.mount(LENS, BACK)
        self.position, self.rotation = None, None

    def put(self, position, rotation):
        """``rotation``: columns to the right, up, and out of the screen."""
        self.position, self.rotation = position, rotation

    def pose(self, x):
        """Where the square is, with what was learned."""
        turn = self.own(x, "turn")
        rotation = self.rotation + np.cross(turn, self.rotation.T).T
        return self.position + self.own(x, "place"), rotation

    def expected(self, x):
        position, rotation = self.pose(x)
        delay = self.own(x, "delay")
        R = x.rotation @ self.R_mount
        seen = [position - x.position_at(self.at) + x.velocity * delay, *rotation.T[:2]]
        w = self.R_mount.T @ x.angular_velocity
        middle, right, up = (v + delay * np.cross(w, v) for v in (R.T @ v for v in seen))
        size, lens = self.own(x, "size")[0], self.own(x, "lens")[0]
        middle = middle * (1 - size) * np.array([1.0, 1.0, 1 - lens])
        return np.concatenate([middle, right, up])

    def jacobian(self, x):  # the place of the square changes, so do not remember a formula
        return self.numeric_jacobian(x) if x.vector.ndim == 1 else super().jacobian(x)


class Eye:
    """Finds the square in pictures."""

    def __init__(self):
        options = cv2.aruco.DetectorParameters()
        options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        options.errorCorrectionRate = 0.3
        self.detector = cv2.aruco.ArucoDetector(_BOOK, options)

    def find(self, picture, size):
        """All the ways the squares in a picture could be placed. ``size`` in metres.

        A list with (middle, directions as columns, pixels of its side) for each, best first.
        ``size`` is None if no square is shown.
        """
        if size is None:
            return []
        image = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return []
        corners, numbers, _ = self.detector.detectMarkers(image)
        height, width = image.shape
        f = FOCAL * max(height, width)
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])
        s = size / 2
        square = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        found = []
        for four, number in zip(corners, [] if numbers is None else numbers.ravel(), strict=True):
            if number != NUMBER:
                continue
            four = four.reshape(4, 2).astype(float)
            pixels = np.sqrt(cv2.contourArea(four.astype(np.float32)))
            _, turns, places, errors = cv2.solvePnPGeneric(
                square, four, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            for turn, place, error in zip(turns, places, np.ravel(errors), strict=True):
                found.append((error, place.ravel(), cv2.Rodrigues(turn)[0], pixels))
        return [f[1:] for f in sorted(found, key=lambda f: f[0])]


def drawing():
    """The square as an SVG picture with a white border, one unit for each cell."""
    bits = cv2.aruco.generateImageMarker(_BOOK, NUMBER, CELLS)
    black = "".join(f"M{x + 1} {y + 1}h1v1h-1z" for y, x in np.argwhere(bits == 0))
    n = CELLS + 2
    return (
        f'<svg viewBox="0 0 {n} {n}" shape-rendering="crispEdges" role="img" '
        f'aria-label="Marker"><path fill="#fff" d="M0 0h{n}v{n}h-{n}z"/><path d="{black}"/></svg>'
    )
