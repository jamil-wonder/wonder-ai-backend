"""Business name and town come out right for sites that used to leave them wrong or blank."""
import unittest

from bs4 import BeautifulSoup

from agents.phase5.questions import _clean_question, spoken_place
from scraping.locations import build_location_info
from scraping.naming import pick_schema_name


def labels(html, url="https://example.com/", phones=()):
    out = build_location_info(schemas=[], soups=[BeautifulSoup(html, "html.parser")], raw_meta={}, page_url=url, phones=phones)
    return [l["label"] for l in out["locations"]]


class BusinessName(unittest.TestCase):
    def test_web_page_title_is_not_the_business_name(self):
        schemas = [{"@type": "WebPage", "name": "Steak Restaurant London - Open-Fire Steakhouse | temper"},
                   {"@type": "WebSite", "name": "temper"}, {"@type": "ImageObject", "name": "diners"}]
        self.assertEqual(pick_schema_name(schemas), "")
        self.assertEqual(pick_schema_name(schemas + [{"@type": ["Organization"], "name": "temper"}]), "temper")


class Town(unittest.TestCase):
    def test_each_london_district_is_offered_separately(self):
        html = ("<footer><p>020 3879 3834</p><p>Soho · 25 Broadwick St, W1F 0DF</p><p>020 3004 6984</p>"
                "<p>City · 2 Angel Court, EC2R 7HJ</p><p>25 Broadwick Street, London W1F 0DF</p></footer>")
        self.assertEqual(labels(html, phones=["+442038793834"]), ["Soho, London, UK", "City of London, London, UK"])

    def test_district_written_before_london(self):
        self.assertEqual(labels("<footer><p>27 Eccleston Place, Belgravia, London SW1W 9NF</p></footer>"), ["Belgravia, London, UK"])

    def test_a_street_is_not_a_district(self):
        self.assertEqual(labels("<footer><p>35 Maiden Lane, London WC2E 7LB</p></footer>"), ["London, UK"])

    def test_a_town_outside_london_keeps_its_name(self):
        self.assertEqual(labels("<footer><p>12 Quay Street, Newcastle, NE1 3DE</p></footer>"), ["Newcastle, UK"])

    def test_town_and_country_line_without_a_postcode(self):
        self.assertEqual(labels("<div><span>Dhaka, Bangladesh</span></div>", phones=["+880 1630-582639"]), ["Dhaka, Bangladesh"])

    def test_places_in_another_country_are_not_taken_as_ours(self):
        self.assertEqual(labels("<p>Paris, France</p>", phones=["+442038793834"]), [])

    def test_several_places_with_nothing_to_choose_between_them_are_left_blank(self):
        self.assertEqual(labels("<p>Paris, France</p><p>Madrid, Spain</p>"), [])

    def test_a_country_is_not_a_town(self):
        self.assertEqual(labels("<p>Bangladesh, Bangladesh</p>", phones=["+880 1630-582639"]), [])

    def test_questions_say_the_town_the_way_customers_do(self):
        self.assertEqual(spoken_place("London, UK"), "London")
        self.assertEqual(spoken_place("Belgravia, London, United Kingdom"), "Belgravia, London")
        self.assertEqual(spoken_place("Paris, France"), "Paris, France")
        self.assertEqual(spoken_place("Austin, TX"), "Austin, TX")

    def test_the_country_is_not_added_back_into_a_question(self):
        self.assertEqual(_clean_question("Which London, UK steakhouses serve rare-breed beef?"), "Which London steakhouses serve rare-breed beef?")
        self.assertEqual(_clean_question("Best steakhouse in Soho, London, UK?"), "Best steakhouse in Soho, London?")
        self.assertEqual(_clean_question("Do UK visitors like it?"), "Do UK visitors like it?")


if __name__ == "__main__":
    unittest.main()
