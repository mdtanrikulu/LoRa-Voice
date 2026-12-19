import UIKit

/// Pages are left with a swipe from the edge, as everywhere on an iPhone. iOS switches that off when the bar at
/// the top is hidden, which it is on every screen here.
extension UINavigationController: @retroactive UIGestureRecognizerDelegate {
    override open func viewDidLoad() {
        super.viewDidLoad()
        interactivePopGestureRecognizer?.delegate = self
    }

    public func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
        // On the first screen there is nothing to go back to.
        viewControllers.count > 1
    }
}
