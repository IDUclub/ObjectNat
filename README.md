# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/IDUclub/ObjectNat/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                  |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------ | -------: | -------: | -------: | -------: | ------: | --------: |
| objectnat/\_\_init\_\_.py                             |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/\_api.py                                    |       14 |        0 |        0 |        0 |    100% |           |
| objectnat/\_config.py                                 |       20 |        0 |        0 |        0 |    100% |           |
| objectnat/\_version.py                                |        1 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/\_\_init\_\_.py                     |        0 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/accessibility/\_\_init\_\_.py       |        7 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/accessibility/\_geometry.py         |      133 |        9 |       28 |        7 |     90% |43, 47, 108, 123, 135, 171, 177-179 |
| objectnat/methods/accessibility/\_utils.py            |      279 |       41 |      112 |       34 |     80% |24, 32-33, 51, 53, 55, 61-\>67, 71, 84, 86, 88, 142, 146, 205-\>207, 221-\>223, 230, 236, 240, 244, 247-248, 251, 257, 291-293, 306-309, 321-\>323, 339-341, 360, 444, 446, 448, 450, 452, 459-\>463, 482, 503, 521, 549, 554 |
| objectnat/methods/accessibility/coverage.py           |       52 |        4 |       16 |        4 |     88% |146, 148, 215, 218 |
| objectnat/methods/accessibility/isochrones.py         |       71 |        4 |       20 |        4 |     91% |201, 240, 247-\>258, 263-271 |
| objectnat/methods/accessibility/needs.py              |       54 |        2 |       16 |        2 |     94% |   91, 145 |
| objectnat/methods/accessibility/opportunities.py      |       75 |        1 |       24 |        1 |     98% |       132 |
| objectnat/methods/accessibility/profile.py            |       26 |        0 |        6 |        0 |    100% |           |
| objectnat/methods/accessibility/radius.py             |       25 |        0 |        4 |        0 |    100% |           |
| objectnat/methods/accessibility/surface.py            |      130 |        0 |       26 |        1 |     99% |   55-\>60 |
| objectnat/methods/air/\_\_init\_\_.py                 |        2 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/air/\_chemistry.py                  |       29 |        0 |        4 |        0 |    100% |           |
| objectnat/methods/air/\_dispersion.py                 |       34 |        0 |        2 |        0 |    100% |           |
| objectnat/methods/air/\_weather.py                    |       67 |        5 |       12 |        3 |     90% |38, 44, 46, 49-50 |
| objectnat/methods/air/emissions.py                    |       43 |        3 |       16 |        6 |     85% |65, 67, 71-\>77, 77-\>80, 83, 86-\>89 |
| objectnat/methods/air/pollution.py                    |      252 |       10 |       64 |       11 |     93% |80, 194-\>196, 197, 199, 202, 208, 214, 218, 278, 301, 354 |
| objectnat/methods/ecology/\_\_init\_\_.py             |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/ecology/\_axes.py                   |      164 |       24 |       70 |       16 |     79% |35, 51-\>27, 73, 76, 78, 89-\>86, 100-104, 111-115, 123-127, 138, 147-\>139, 153, 158-\>154, 164, 191, 194, 195-\>201 |
| objectnat/methods/ecology/\_elements.py               |       77 |        2 |       16 |        2 |     96% |   95, 113 |
| objectnat/methods/ecology/\_grid.py                   |       84 |        5 |        8 |        1 |     93% |111-115, 127 |
| objectnat/methods/ecology/\_routes.py                 |      475 |       44 |      136 |       17 |     88% |152-\>156, 170, 203-218, 244, 297, 304, 311, 389-390, 398-\>396, 419-\>417, 427, 436-\>461, 443-460, 491, 500, 505-506, 510 |
| objectnat/methods/ecology/environment.py              |      256 |       23 |       40 |       13 |     88% |118-\>120, 152-153, 240, 242, 246, 315, 319, 357-363, 383-\>exit, 387-394, 397-\>400, 401, 432-434 |
| objectnat/methods/ecology/network.py                  |      424 |       19 |      106 |       18 |     93% |209-211, 235, 245-\>249, 277, 358, 369-\>373, 415, 439, 482-484, 558, 561-\>553, 588, 593, 596, 607, 664, 703, 730 |
| objectnat/methods/ecology/scales.py                   |       48 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/insolation/\_\_init\_\_.py          |        2 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/insolation/\_points.py              |       75 |        2 |       28 |        3 |     95% |28, 67, 94-\>100 |
| objectnat/methods/insolation/\_sun.py                 |       43 |        1 |        2 |        1 |     96% |        83 |
| objectnat/methods/insolation/\_trees.py               |      133 |        4 |       38 |        2 |     96% |43, 66-67, 124 |
| objectnat/methods/insolation/daylight.py              |       96 |        3 |       20 |        2 |     96% |159, 161-162 |
| objectnat/methods/insolation/insolation.py            |      268 |       10 |       82 |       12 |     94% |167-\>173, 171-\>173, 183, 357, 405, 424, 426-427, 429, 465-\>471, 626, 629, 631 |
| objectnat/methods/noise/\_\_init\_\_.py               |        2 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/noise/noise\_grid.py                |      424 |       29 |      152 |       24 |     90% |55, 66-\>68, 253, 255, 263, 272, 276, 282, 296, 339, 360-364, 392-\>396, 417, 532-\>538, 549-\>556, 563, 601, 616, 680-\>715, 725, 734, 736, 742-749, 765, 766-\>762 |
| objectnat/methods/noise/noise\_init\_data.py          |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/noise/noise\_reduce.py              |       64 |        4 |       24 |        5 |     90% |31-\>exit, 86, 89, 94, 96 |
| objectnat/methods/noise/road\_noise.py                |       33 |        2 |       14 |        3 |     89% |64, 66-\>69, 75 |
| objectnat/methods/provision/\_\_init\_\_.py           |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/provision/\_matrix.py               |       48 |        0 |       12 |        0 |    100% |           |
| objectnat/methods/provision/provision.py              |       29 |        1 |        8 |        3 |     89% |73-\>75, 75-\>77, 115 |
| objectnat/methods/provision/provision\_calculating.py |      135 |        5 |       50 |        5 |     95% |27, 29, 43, 45, 207 |
| objectnat/methods/provision/provision\_exceptions.py  |       36 |        0 |       16 |        0 |    100% |           |
| objectnat/methods/provision/provision\_result.py      |       73 |        5 |       30 |        7 |     88% |57, 59, 61, 96-\>98, 120-\>122, 149, 151 |
| objectnat/methods/utils/\_\_init\_\_.py               |        0 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/utils/\_building\_details.py        |      234 |        2 |       36 |        3 |     98% |204-\>207, 304, 306 |
| objectnat/methods/utils/buildings.py                  |       57 |        1 |       18 |        1 |     97% |       106 |
| objectnat/methods/utils/examples.py                   |       60 |        0 |       16 |        0 |    100% |           |
| objectnat/methods/utils/geom\_utils.py                |       34 |       10 |        8 |        1 |     69% | 17-26, 53 |
| objectnat/methods/utils/inputs.py                     |      133 |        6 |       72 |        6 |     93% |26, 162, 164, 167-168, 179-\>exit, 201 |
| objectnat/methods/utils/raster.py                     |      227 |       84 |       52 |       12 |     61% |19, 47, 58, 71-\>68, 128-129, 144-\>146, 163, 206-207, 219-226, 233-234, 275-289, 328-348, 352-375, 407, 409, 415-422, 424, 427, 429 |
| objectnat/methods/utils/scene.py                      |      251 |       17 |       96 |       17 |     90% |105, 136, 138, 156, 161, 163, 196, 202-\>204, 274, 288, 290, 296, 301-302, 318, 320, 329-330, 352-\>exit |
| objectnat/methods/utils/skeleton.py                   |       57 |       18 |       18 |        6 |     65% |85, 87, 89, 99, 121-122, 132-144 |
| objectnat/methods/utils/trees.py                      |       10 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/utils/vectorize.py                  |      294 |       21 |      114 |       18 |     90% |32, 34, 39, 42, 48, 50, 61, 112, 118, 125, 127, 182-\>187, 201, 220-225, 321, 338, 416, 418 |
| objectnat/methods/visibility/\_\_init\_\_.py          |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/visibility/\_native.py              |       83 |        3 |       24 |        5 |     93% |112-\>114, 122, 132, 135-\>129, 150 |
| objectnat/methods/visibility/catchment.py             |       85 |        5 |       22 |        5 |     91% |87, 101, 145, 149, 188 |
| objectnat/methods/visibility/isovist.py               |       89 |        2 |        4 |        1 |     97% |     72-73 |
| objectnat/methods/visibility/viewshed.py              |      135 |       19 |       42 |        9 |     80% |123-\>120, 202-207, 212-\>217, 215, 218, 220, 250-252, 265-270, 283 |
| objectnat/methods/visibility/visibility\_analysis.py  |       99 |        6 |       28 |        3 |     93% |40-41, 64-65, 70, 195 |
| objectnat/methods/water/\_\_init\_\_.py               |        3 |        0 |        0 |        0 |    100% |           |
| objectnat/methods/water/\_basins.py                   |      119 |        6 |       12 |        3 |     92% |24-\>27, 128-129, 149-152 |
| objectnat/methods/water/\_cells.py                    |      201 |        0 |       10 |        0 |    100% |           |
| objectnat/methods/water/\_discharge.py                |      113 |        1 |       20 |        2 |     98% |91-\>106, 131 |
| objectnat/methods/water/\_graph.py                    |      150 |        9 |       18 |        2 |     91% |64-68, 119-122 |
| objectnat/methods/water/network.py                    |      102 |        8 |       34 |        9 |     88% |58, 60, 144, 151, 181, 184, 188-\>195, 190, 193 |
| objectnat/methods/water/spill.py                      |      115 |        5 |       24 |        5 |     93% |89, 91, 110, 238, 241 |
| **TOTAL**                                             | **6969** |  **485** | **1870** |  **315** | **90%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/IDUclub/ObjectNat/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/IDUclub/ObjectNat/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/IDUclub/ObjectNat/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/IDUclub/ObjectNat/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FIDUclub%2FObjectNat%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/IDUclub/ObjectNat/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.