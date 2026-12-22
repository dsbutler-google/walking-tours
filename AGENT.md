/plan Create an web-enabled 'walking tours' app that plots a scenic walking route from a selected start position, taking in the most significant landmarks or picturesque viewpoints en route.

The app should start by displaying Google Maps and allow users to select:
- a starting point on the map
- the approximate duration of the walk (eg. 30 mins, 1 hr, 2 hrs, 4 hrs, etc)
- provide a toggle that decides whether the route circular route back to the starting point or not
- provides a 'generate route' to generate and display the route once the above parameters have been defined

The app should then overlay the route on Google Maps and provide clickable markers for each the points of interest. When the user clicks on the point of interest it should show/hide 100-200 words of engaging historical information about the selected point of interest.

It should use specialised agents to:
- identify 20-30 nearby points of interest
- categorise the points of interest by location and significance
- generate an appropriate walking route, maximising the number and significance of points of interest that can be be included
- validate that the selected walking route is achievable within the duration
- validate that the selected walking route is safe and uses footpaths
- generate engaging historical notes for each of the included points of interest

The app should be written in python and use the flask framework. It should use Google ADK framework. It should clearly specify what API keys are required, and these should be consumed as environment variables.
