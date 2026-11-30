// The 21 UC Merced land-use classes, in the index order used by the models
// (alphabetical, see utils.CLASS_NAMES). Descriptions explain what each class
// looks like from above; they are not model outputs.
export const CLASS_INFO = {
  agricultural: { label: 'Agricultural', group: 'Natural & rural', description: 'Cultivated fields with regular crop rows or field boundaries.' },
  airplane: { label: 'Airplane', group: 'Transport', description: 'Aircraft parked on aprons or taxiways at airports.' },
  baseballdiamond: { label: 'Baseball diamond', group: 'Recreation', description: 'Diamond-shaped infield of bare soil surrounded by grass.' },
  beach: { label: 'Beach', group: 'Natural & rural', description: 'Sandy shoreline where land meets surf and open water.' },
  buildings: { label: 'Buildings', group: 'Urban', description: 'Large commercial or industrial roofs with little vegetation.' },
  chaparral: { label: 'Chaparral', group: 'Natural & rural', description: 'Dry scrubland of sparse, low shrubs on bare ground.' },
  denseresidential: { label: 'Dense residential', group: 'Residential', description: 'Tightly packed houses with small yards and narrow streets.' },
  forest: { label: 'Forest', group: 'Natural & rural', description: 'Continuous tree canopy with little visible ground.' },
  freeway: { label: 'Freeway', group: 'Transport', description: 'Multi-lane highways, usually with vehicles and lane markings.' },
  golfcourse: { label: 'Golf course', group: 'Recreation', description: 'Manicured fairways and greens bordered by trees and sand traps.' },
  harbor: { label: 'Harbor', group: 'Transport', description: 'Boats moored along docks and piers in sheltered water.' },
  intersection: { label: 'Intersection', group: 'Transport', description: 'Crossing roads, often with crosswalks and surrounding lots.' },
  mediumresidential: { label: 'Medium residential', group: 'Residential', description: 'Detached houses on moderate lots with trees and lawns.' },
  mobilehomepark: { label: 'Mobile home park', group: 'Residential', description: 'Rows of narrow, uniform mobile homes along internal roads.' },
  overpass: { label: 'Overpass', group: 'Transport', description: 'A road or ramp bridging over another roadway.' },
  parkinglot: { label: 'Parking lot', group: 'Urban', description: 'Paved area with marked bays, typically filled with cars.' },
  river: { label: 'River', group: 'Natural & rural', description: 'Winding watercourse, often lined with vegetation.' },
  runway: { label: 'Runway', group: 'Transport', description: 'Long, straight airport runway with threshold markings.' },
  sparseresidential: { label: 'Sparse residential', group: 'Residential', description: 'Large homes spread out on big, vegetated lots.' },
  storagetanks: { label: 'Storage tanks', group: 'Urban', description: 'Circular industrial tanks for liquids or gas.' },
  tenniscourt: { label: 'Tennis court', group: 'Recreation', description: 'Rectangular hard courts with visible line markings.' },
};

export const CLASS_NAMES = Object.keys(CLASS_INFO);

export const sampleUrl = (name) => `/samples/${name}.jpg`;
