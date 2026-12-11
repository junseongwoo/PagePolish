import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from bleedthrough import ALIGNMENT_SIZE, apply_showthrough, correct_showthrough, find_showthrough, front_evidence
from engine import ANALYSIS_HEIGHT, ANALYSIS_WIDTH, Settings, analyze, panel_boxes, paper_color, read_image
from paper_tone import paper_grid, to_lab


class EdgeRegressionTests(unittest.TestCase):
    def assert_changes_inside_profiles(self, original, result):
        h,w = original.shape[:2]
        changed = np.any(original!=result.corrected,axis=2)
        allowed = np.zeros((h,w),dtype=bool)
        for side,profile in enumerate((result.left_profile,result.right_profile)):
            for start,end,depth in profile:
                if depth:
                    if side==0:
                        allowed[start:end,:depth] = True
                    else:
                        allowed[start:end,w-depth:] = True
        self.assertFalse(np.any(changed & ~allowed))

    def sample(self, number, book="필기-1 정처기"):
        app_folder = Path(__file__).resolve().parent
        project = app_folder.parent
        archive = project.with_name(f"{project.name}-archive")
        pattern = f"* - {number}.jpg"
        for folder in (app_folder / "fixtures" / book, archive / f"iPhone 16 Pro - {book}"):
            image = next(folder.glob(pattern), None)
            if image is not None:
                return read_image(image)
        self.skipTest(f"scan fixture {number} is unavailable")

    def test_practical_book_repairs_either_edge_when_folio_is_missing(self):
        original = self.sample(400, "정처기 실기")
        h, w = original.shape[:2]
        sample = np.s_[round(h*.64):round(h*.79), :round(w*.085)]
        for mirrored in (False, True):
            image = original[:, ::-1].copy() if mirrored else original
            result = analyze(image, Settings(inset=20, practical=True))
            self.assertEqual(result.shapes.get("edge_shadow"), 1)
            self.assert_changes_inside_profiles(image, result)
            restored = result.corrected[:, ::-1] if mirrored else result.corrected
            before = cv2.cvtColor(original[sample], cv2.COLOR_BGR2GRAY)
            after = cv2.cvtColor(restored[sample], cv2.COLOR_BGR2GRAY)
            self.assertGreater(np.count_nonzero(before < 175), 5000)
            self.assertLess(np.count_nonzero(after < 175), 20)

    def test_practical_gray_tone_preserves_brightness_and_colored_sidebar(self):
        settings = Settings(inset=20, practical=True, paper_tone=True)
        sidebar_page = self.sample(224, "정처기 실기")
        sidebar = analyze(sidebar_page, settings)
        self.assertGreater(sidebar.paper_bands[0], sidebar_page.shape[1]*.22)
        side_output = sidebar.corrected if sidebar.corrected is not None else sidebar_page
        np.testing.assert_array_equal(side_output[:, :sidebar.paper_bands[0]],
                                      sidebar_page[:, :sidebar.paper_bands[0]])

        gray_page = self.sample(136, "정처기 실기")
        toned = analyze(gray_page, settings)
        h, w = gray_page.shape[:2]
        sample = np.s_[round(h*.755):round(h*.81):3, round(w*.6):round(w*.8):3]
        before = np.median(to_lab(gray_page[sample]), axis=(0, 1))
        after = np.median(to_lab(toned.corrected[sample]), axis=(0, 1))
        self.assertLess(abs(after[0]-before[0]), .25)
        self.assertGreater(after[1]-before[1], 2)

    def test_practical_edge_patch_samples_margin_before_pink_code_box(self):
        image = self.sample(422, "정처기 실기")
        result = analyze(image, Settings(inset=20, practical=True, paper_tone=True))
        self.assertEqual(result.shapes.get("finger"), 1)
        h = image.shape[0]
        rows = slice(round(h*.492), round(h*.526))
        fill = np.median(result.corrected[rows, 10:30], axis=(0, 1))
        local_paper = np.median(result.corrected[rows, 80:110], axis=(0, 1))
        self.assertLess(np.max(np.abs(fill-local_paper)), 5)

    def test_practical_ten_pixel_profile_handles_skin_color_on_either_side(self):
        for page, edge in ((15, 0), (427, 1), (478, 0)):
            with self.subTest(page=page):
                image = self.sample(page, "정처기 실기")
                result = analyze(image, Settings(inset=10, practical=True))
                self.assertGreaterEqual(result.shapes.get("finger",0), 1)
                self.assert_changes_inside_profiles(image, result)
                if edge:
                    image, after = image[:, ::-1], result.corrected[:, ::-1]
                else:
                    after = result.corrected
                depth = round(image.shape[1]*.035)
                def skin(a):
                    b, g, r = np.moveaxis(a[:, :depth].astype(np.int16), -1, 0)
                    return ((r-b >= 30) & (g-b >= 11) & (r-g < .68*(r-b)))
                visible = skin(image)
                self.assertGreater(np.count_nonzero(visible), 1000)
                self.assertLess(np.count_nonzero(skin(after) & visible), .20*visible.sum())

    def test_practical_fill_transfers_local_grain_from_printed_blue_band(self):
        image = self.sample(270, "정처기 실기")
        result = analyze(image, Settings(inset=10, practical=True))
        self.assertEqual(result.shapes.get("paper_texture"), 1)
        self.assert_changes_inside_profiles(image, result)
        core = result.corrected[930:1030, 8:37]
        margin = image[930:1030, 115:160]

        def grain_level(patch):
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
            return np.std(gray - cv2.GaussianBlur(gray, (0, 0), 2.2))

        strength = grain_level(core) / grain_level(margin)
        self.assertGreater(strength, .45)
        self.assertLess(strength, 1.6)

    def test_practical_contact_reduces_finger_remnant_next_to_tip_box(self):
        image = self.sample(427, "정처기 실기")
        result = analyze(image, Settings(inset=10, practical=True))
        self.assertEqual(result.shapes.get("edge_contact"), 1)
        self.assert_changes_inside_profiles(image, result)
        nearby = result.corrected[:, ::-1][1347:1408, 50:116].astype(np.int16)
        b, g, r = np.moveaxis(nearby, -1, 0)
        warm = (r-b >= 18) & (g-b >= 4) & (r-g < .78*(r-b))
        self.assertLess(np.count_nonzero(warm), 90)
        adjacent = np.s_[1310:1510, -370:-95]
        np.testing.assert_array_equal(result.corrected[adjacent], image[adjacent])
        box = np.s_[1310:1580, -370:-95]
        strokes = cv2.cvtColor(image[box], cv2.COLOR_BGR2GRAY) < 172
        np.testing.assert_array_equal(result.corrected[box][strokes], image[box][strokes])

    def test_practical_partial_shadow_repair_keeps_nearby_print(self):
        image = self.sample(115, "정처기 실기")
        result = analyze(image, Settings(inset=10, practical=True))
        self.assertEqual(result.shapes.get("edge_shadow"), 1)
        self.assert_changes_inside_profiles(image, result)
        area = np.s_[1285:1645, :60]
        before = cv2.cvtColor(image[area], cv2.COLOR_BGR2GRAY)
        after = cv2.cvtColor(result.corrected[area], cv2.COLOR_BGR2GRAY)
        self.assertGreater(np.count_nonzero(before < 155), 9000)
        self.assertLess(np.count_nonzero(after < 155), 35)
        np.testing.assert_array_equal(result.corrected[1200:1700, 160:380],
                                      image[1200:1700, 160:380])

    def test_practical_red_index_stays_intact_and_is_not_reviewed_as_a_shadow(self):
        image = self.sample(106, "정처기 실기")
        result = analyze(image, Settings(inset=10, practical=True))
        self.assertEqual(result.status, "clean")
        self.assertNotIn("right:guard", result.review_reasons)
        self.assertIsNone(result.corrected)

    def test_page_48_retains_hand_repair_when_inset_is_increased(self):
        original = self.sample(48)
        before = cv2.cvtColor(original[1580:1660,:105],cv2.COLOR_BGR2GRAY)
        self.assertGreater(np.count_nonzero(before < 210),1000)
        result = analyze(original,Settings(inset=24))
        after = cv2.cvtColor(result.corrected[1580:1660,:105],cv2.COLOR_BGR2GRAY)
        self.assertEqual(np.count_nonzero(after < 210),0)
        print_rows = range(1537,1571)
        used_at_ink = min(depth for a,b,depth in result.left_profile if any(a<=y<b for y in print_rows))
        self.assertLess(used_at_ink,result.left_limit)
        np.testing.assert_array_equal(result.corrected[1537:1571,138:185], original[1537:1571,138:185])
        self.assert_changes_inside_profiles(original,result)

    def test_page_50_restores_corner_and_preserves_header(self):
        original = self.sample(50)
        w = original.shape[1]
        before = cv2.cvtColor(original[:45,w-46:],cv2.COLOR_BGR2GRAY)
        self.assertGreater(np.count_nonzero(before < 210),1000)
        for inset in (10,16,24):
            with self.subTest(inset=inset):
                result = analyze(original,Settings(inset=inset))
                self.assertTrue(any(side=="right" and start<=10 for side,start,_ in result.corners))
                self.assertIn('"right"', json.dumps(result.record()))
                changed = cv2.cvtColor(result.corrected[:45,w-46:],cv2.COLOR_BGR2GRAY)
                self.assertEqual(np.count_nonzero(changed < 210),0)
                self.assertGreaterEqual(float(np.percentile(changed[8:42],10)),249)
                np.testing.assert_array_equal(result.corrected[117:149,w-125:w-55],original[117:149,w-125:w-55])
                self.assert_changes_inside_profiles(original,result)

    def test_page_58_treats_dark_section_as_part_of_connected_corner(self):
        original = self.sample(58)
        result = analyze(original,Settings())
        region = np.s_[27:52,-60:]
        self.assertGreater(np.count_nonzero(cv2.cvtColor(original[region],cv2.COLOR_BGR2GRAY)<220),400)
        self.assertEqual(np.count_nonzero(cv2.cvtColor(result.corrected[region],cv2.COLOR_BGR2GRAY)<220),0)
        self.assert_changes_inside_profiles(original,result)

    def test_box_rules_at_the_users_20_pixel_inset(self):
        fixtures = {
            488: (105, range(743,873), slice(1575,1590)),
            490: (108, range(1181,1451), slice(1586,1598)),
            508: (103, range(284,1018), slice(1637,1649)),
            509: (130, range(670,900), slice(1490,1500)),
        }
        for number,(depth,ys,xs) in fixtures.items():
            with self.subTest(page=number):
                original = self.sample(number)
                result = analyze(original,Settings(inset=20))
                self.assertEqual(result.status,"corrected")
                target_row = (ys.start+ys.stop)//2
                limit = next(v for a,b,v in result.right_profile if a<=target_row<b)
                self.assertLessEqual(limit,depth-18)
                np.testing.assert_array_equal(
                    result.corrected[ys.start:ys.stop,xs], original[ys.start:ys.stop,xs],
                )
                self.assert_changes_inside_profiles(original,result)

    def test_known_outer_margin_is_still_processed_when_inner_geometry_is_uncertain(self):
        h,w = 1800,1280
        image = np.full((h,w,3),255,dtype=np.uint8)
        for y in range(220,1520,87):
            cv2.putText(image,"body text",(163,y),cv2.FONT_HERSHEY_SIMPLEX,.53,(23,23,23),1,cv2.LINE_AA)
        cv2.putText(image,"1024",(104,1738),cv2.FONT_HERSHEY_SIMPLEX,.58,(15,15,15),2,cv2.LINE_AA)
        cv2.ellipse(image,(0,650),(38,100),0,0,360,(94,111,153),-1)
        result = analyze(image,Settings(inset=20))
        self.assertEqual(result.status,"partial")
        self.assertEqual(result.review_reasons,{"right:gutter":1})
        self.assertIsNone(result.right_limit)
        np.testing.assert_array_equal(result.corrected[:,w//2:],image[:,w//2:])
        self.assert_changes_inside_profiles(image,result)

    def test_isolated_rule_does_not_block_the_whole_gutter(self):
        original = self.sample(2)
        result = analyze(original,Settings(inset=20))
        self.assertEqual(result.status,"corrected")
        self.assertGreater(result.changed,100_000)
        self.assertTrue(any(depth < result.right_limit for a,b,depth in result.right_profile))
        self.assert_changes_inside_profiles(original,result)

    def test_page_2_shadows_do_not_extend_printed_rules(self):
        original = self.sample(2)
        shadow_rows = ((1375,1405),(1478,1489),(1586,1599))
        for inset in (10,20):
            with self.subTest(inset=inset):
                result = analyze(original,Settings(inset=inset))
                for start,end in shadow_rows:
                    region = np.s_[start:end,-74:-52]
                    gray_before = cv2.cvtColor(original[region],cv2.COLOR_BGR2GRAY)
                    gray_after = cv2.cvtColor(result.corrected[region],cv2.COLOR_BGR2GRAY)
                    self.assertGreater(gray_after.mean()-gray_before.mean(),30)
                    np.testing.assert_array_equal(
                        result.corrected[start:end,-230:-130],original[start:end,-230:-130],
                    )
                self.assert_changes_inside_profiles(original,result)

    def test_page_8_restores_isolated_scratch_and_slanted_fold(self):
        original = self.sample(8)
        scratch = np.s_[1401:1555,98:107]
        fold = np.s_[970:1140,-16:-15]
        for inset in (10,20):
            with self.subTest(inset=inset):
                result = analyze(original,Settings(inset=inset))
                self.assertEqual(result.status,"corrected")
                self.assertEqual(np.count_nonzero(cv2.cvtColor(result.corrected[scratch],cv2.COLOR_BGR2GRAY)<222),0)
                self.assertGreaterEqual(cv2.cvtColor(result.corrected[fold],cv2.COLOR_BGR2GRAY).mean(),250)
                print_area = np.s_[1000:1070,-187:-98]
                np.testing.assert_array_equal(result.corrected[print_area],original[print_area])
                self.assert_changes_inside_profiles(original,result)

    def test_page_528_removes_rim_connected_to_the_bottom(self):
        original = self.sample(528)
        result = analyze(original,Settings(inset=20))
        rim = np.s_[2087:2420,:10]
        folio = np.s_[2290:2360,106:201]
        self.assertGreater(np.count_nonzero(cv2.cvtColor(original[rim],cv2.COLOR_BGR2GRAY)<200),400)
        self.assertEqual(np.count_nonzero(cv2.cvtColor(result.corrected[rim],cv2.COLOR_BGR2GRAY)<200),0)
        np.testing.assert_array_equal(result.corrected[folio],original[folio])
        self.assert_changes_inside_profiles(original,result)

    def test_edge_objects_do_not_leave_protected_horizontal_bands(self):
        slices = {
            17: np.s_[1269:1296,-62:],
            212: np.s_[1884:1907,:60],
            274: np.s_[1791:1812,:65],
            318: np.s_[1375:1397,:55],
            376: np.s_[1593:1749,:64],
            412: np.s_[1231:1254,:55],
            454: np.s_[1451:1473,:60],
        }
        for number, region in slices.items():
            with self.subTest(page=number):
                original = self.sample(number)
                result = analyze(original,Settings(inset=20))
                after = cv2.cvtColor(result.corrected[region],cv2.COLOR_BGR2GRAY)
                self.assertEqual(np.count_nonzero(after<220),0)
                self.assert_changes_inside_profiles(original,result)

    def test_narrow_rim_is_rechecked_after_color_repair(self):
        for number, region in ((423,np.s_[750:1850,:16]),(487,np.s_[320:640,:22])):
            with self.subTest(page=number):
                original = self.sample(number)
                result = analyze(original,Settings(inset=20))
                before = cv2.cvtColor(original[region],cv2.COLOR_BGR2GRAY)
                after = cv2.cvtColor(result.corrected[region],cv2.COLOR_BGR2GRAY)
                self.assertGreater(np.count_nonzero(before<220),400)
                self.assertLess(np.count_nonzero(after<220),25)
                self.assert_changes_inside_profiles(original,result)

    def test_printed_blue_band_at_the_right_crop_stays_intact(self):
        result = analyze(self.sample(78),Settings(inset=20))
        self.assertEqual(result.status,"clean")
        self.assertIsNone(result.corrected)

    def test_optional_paper_tone_lightens_local_warm_cast(self):
        for number,region in ((85,np.s_[1563:1591,368:396]),(137,np.s_[2221:2249,1340:1368])):
            with self.subTest(page=number):
                original = self.sample(number)
                edges = analyze(original,Settings(inset=20))
                color = analyze(original,Settings(inset=20,paper_tone=True))
                self.assertEqual(edges.paper_changed,0)
                self.assertGreater(color.paper_changed,100_000)
                self.assertEqual(color.review_reasons,edges.review_reasons)
                before = to_lab(edges.corrected[region])[:,:,2]
                after = to_lab(color.corrected[region])[:,:,2]
                self.assertLess(np.median(after),np.median(before)*.36)
                original_lab = to_lab(edges.corrected)
                protected = ((original_lab[:,:,0]<=46) | (original_lab[:,:,2]<-16) |
                             np.all(edges.corrected==255,axis=2))
                adjusted = np.any(color.corrected!=edges.corrected,axis=2)
                self.assertFalse(np.any(adjusted & protected))
                self.assertEqual(color.paper_changed,np.count_nonzero(adjusted))
                self.assertEqual(color.changed,np.count_nonzero(np.any(color.corrected!=original,axis=2)))

    def test_paper_tone_respects_cover_and_manual_hold(self):
        settings = Settings(paper_tone=True)
        cover = analyze(self.sample(147),settings)
        held = analyze(self.sample(85),settings,"hold")
        self.assertEqual((cover.status,held.status),("excluded","review"))
        for result in (cover,held):
            self.assertIsNone(result.corrected)
            self.assertEqual(result.paper_changed,0)

    def test_paper_grid_keeps_large_warm_patches_when_other_tiles_are_white(self):
        paper = np.full((400,460,3),255,dtype=np.uint8)
        paper[90:320,70:110] = (30,35,45)
        self.assertIsNone(paper_grid(paper))
        paper[125:385,190:420] = (211,236,244)
        grid = paper_grid(paper)
        self.assertIsNotNone(grid)
        self.assertGreater(grid[:,:,2].max(),8)

    def test_showthrough_uses_matching_rear_and_preserves_front_ink(self):
        front = self.sample(137)
        rear = self.sample(138)
        wrong = self.sample(136)
        self.assertIsNone(find_showthrough(front,wrong))
        hint,support,fit = find_showthrough(front,rear)
        self.assertGreater(len(fit.points),fit.coarse_count)
        baseline = analyze(front,Settings(inset=20,paper_tone=True)).corrected
        output = apply_showthrough(baseline,hint,support)
        lab = to_lab(baseline)
        protected = (lab[:,:,0]<=75) | (lab[:,:,2]<=-9) | np.all(baseline==255,axis=2)
        np.testing.assert_array_equal(output[protected],baseline[protected])
        before,after = (front_evidence(cv2.resize(x,ALIGNMENT_SIZE,interpolation=cv2.INTER_AREA))[0]
                        for x in (baseline,output))
        sample = (hint>=20) & (support>=.43) & (before>=1.4)
        self.assertGreater(np.count_nonzero(sample),1500)
        self.assertLess(after[sample].mean(),before[sample].mean()*.6)

    def test_showthrough_protects_a_pale_blue_printed_band(self):
        image = np.full((210,300,3),252,dtype=np.uint8)
        lab_color = np.array([[[87,-2,-7]]],dtype=np.float32)
        blue = np.rint(cv2.cvtColor(lab_color,cv2.COLOR_Lab2BGR)[0,0]*255).astype(np.uint8)
        image[38:63,32:268] = blue
        image[45:53,120:130] = blue - 16
        image[116:124,112:124] = (221,226,230)
        rear = np.zeros(image.shape[:2],np.float32)
        rear[45:53,120:130] = 30
        rear[116:124,112:124] = 30
        confidence = np.full_like(rear,.62)
        output = correct_showthrough(image,rear,confidence,1.)
        self.assertIsNotNone(output)
        np.testing.assert_array_equal(output[38:63,32:268],image[38:63,32:268])
        self.assertGreater(output[116:124,112:124].mean(),image[116:124,112:124].mean())

    def test_right_page_uses_chapter_at_page_43_and_keeps_the_shaded_title(self):
        original = self.sample(43)
        h,w=original.shape[:2]
        scale=min(1,ANALYSIS_WIDTH/w,ANALYSIS_HEIGHT/h)
        small = cv2.resize(original,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        paper,_,_ = paper_color(small)
        panels = panel_boxes(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),w,h,paper)
        self.assertTrue(any(box.y0<=275<=box.y1 and abs(w-box.x1-123)<=5 for box in panels))
        result = analyze(original,Settings(inset=20))
        self.assertEqual((result.side,result.right_anchor,result.status),("R","chapter","corrected"))
        self.assertLess(abs(result.right_boundary-123),4)
        np.testing.assert_array_equal(result.corrected[255:314,1395:1582],original[255:314,1395:1582])
        self.assert_changes_inside_profiles(original,result)

    def test_warm_hand_fragments_are_removed_without_removing_other_ink(self):
        for number,region in ((38,np.s_[1464:1508,:68]),(46,np.s_[1862:1875,:55])):
            with self.subTest(page=number):
                original = self.sample(number)
                result = analyze(original,Settings(inset=20))
                self.assertEqual(result.status,"corrected")
                def warm_pixels(a):
                    blue,green,red=a.astype(np.int16).transpose(2,0,1)
                    return np.count_nonzero((red-blue>=23)&(red-green>=8))
                before = warm_pixels(original[region])
                after = warm_pixels(result.corrected[region])
                self.assertGreater(before,200)
                self.assertLess(after,40)
                self.assert_changes_inside_profiles(original,result)

    def test_tall_explanation_panel_at_page_241_is_not_left_for_review(self):
        result = analyze(self.sample(241),Settings(inset=20))
        self.assertEqual((result.status,result.right_anchor),("clean","chapter"))
        self.assertIsNone(result.corrected)
        self.assertTrue(any(a<=1840<b and depth<result.right_limit
                            for a,b,depth in result.right_profile))

    def test_left_corner_matches_warm_paper_and_guard_works_on_both_sides(self):
        height,width = 1800,1280
        paper = np.array([235,245,252],dtype=np.uint8)
        image = np.broadcast_to(paper,(height,width,3)).copy()
        right_text = "ordinary gutter margin"
        text_width = cv2.getTextSize(right_text,cv2.FONT_HERSHEY_SIMPLEX,.54,1)[0][0]
        for y in range(220,1530,62):
            cv2.putText(image,"This line establishes the ordinary edge of the text column.",(158,y),
                        cv2.FONT_HERSHEY_SIMPLEX,.54,(28,29,32),1,cv2.LINE_AA)
            cv2.putText(image,right_text,(width-115-text_width,y),
                        cv2.FONT_HERSHEY_SIMPLEX,.54,(28,29,32),1,cv2.LINE_AA)
        cv2.putText(image,"1024",(103,1738),cv2.FONT_HERSHEY_SIMPLEX,.58,(15,15,15),2,cv2.LINE_AA)
        cv2.putText(image,"09",(73,802),cv2.FONT_HERSHEY_SIMPLEX,.63,(13,14,15),2,cv2.LINE_AA)
        cv2.putText(image,"07",(width-52,965),cv2.FONT_HERSHEY_SIMPLEX,.63,(13,14,15),2,cv2.LINE_AA)
        cv2.ellipse(image,(4,6),(27,26),0,0,360,(123,126,132),-1)
        result = analyze(image,Settings())
        self.assertEqual(result.side,"L")
        self.assertTrue(any(side=="left" for side,_,_ in result.corners))
        np.testing.assert_array_equal(result.corrected[7,8],paper)
        left_depth = next(depth for a,b,depth in result.left_profile if a<=795<b)
        self.assertLessEqual(left_depth,73-9)
        self.assertLessEqual(result.right_limit,52-9)
        np.testing.assert_array_equal(result.corrected[783:805,71:103],image[783:805,71:103])
        np.testing.assert_array_equal(result.corrected[945:967,-55:],image[945:967,-55:])
        self.assert_changes_inside_profiles(image,result)
        mirrored = np.ascontiguousarray(image[:,::-1])
        right_page = analyze(mirrored,Settings())
        self.assertEqual(right_page.side,"R")
        right_depth = next(depth for a,b,depth in right_page.right_profile if a<=795<b)
        self.assertLessEqual(right_depth,73-9)
        np.testing.assert_array_equal(right_page.corrected[7,-9],paper)
        np.testing.assert_array_equal(right_page.corrected[783:805,-103:-71],mirrored[783:805,-103:-71])
        self.assert_changes_inside_profiles(mirrored,right_page)


if __name__ == "__main__":
    unittest.main()
