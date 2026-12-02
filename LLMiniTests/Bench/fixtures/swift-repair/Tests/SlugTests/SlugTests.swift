import Slug
import XCTest

final class SlugTests: XCTestCase {
    func testRepeatedWhitespaceAndCase() {
        XCTAssertEqual(makeSlug("  Hello\t  WORLD\n"), "hello-world")
    }

    func testWhitespaceOnly() {
        XCTAssertEqual(makeSlug("\t  \n"), "")
    }

    func testOrdinaryPunctuation() {
        XCTAssertEqual(makeSlug("Hello, World!"), "hello,-world!")
    }
}
