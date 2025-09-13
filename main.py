from flask import Flask, render_template_string, make_response, request
import folium
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import math
import osmnx as ox
import networkx as nx
from geopy.distance import geodesic
import requests
import functools
import time
import concurrent.futures
import json
import os
import csv
from datetime import datetime

app = Flask(__name__)

# Replace with your Google Maps API key
GOOGLE_MAPS_API_KEY = "AIzaSyDdhf7WX0oCutBiD43YoPmPIzmolsnXq0c"

# Cache for road networks
road_network_cache = {}

# Cache for Google Maps API responses
geocode_cache = {}

# Single CSV file for all addresses
ADDRESSES_CSV = 'saved_addresses.csv'

def load_addresses_from_csv():
    addresses = {}
    if os.path.exists(ADDRESSES_CSV):
        with open(ADDRESSES_CSV, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                addresses[row['Address']] = {
                    'coordinates': (float(row['Latitude']), float(row['Longitude'])),
                    'location': row['Location']
                }
    return addresses

def save_addresses_to_csv(addresses_data):
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(ADDRESSES_CSV) or '.', exist_ok=True)

    # Load existing addresses
    existing_addresses = load_addresses_from_csv()

    # Update with new addresses
    for location, data in addresses_data.items():
        existing_addresses[data['address']] = {
            'coordinates': data['coordinates'],
            'location': location
        }

    # Write all addresses to CSV
    with open(ADDRESSES_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['Location', 'Address', 'Latitude', 'Longitude']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for address, data in existing_addresses.items():
            writer.writerow({
                'Location': data['location'],
                'Address': address,
                'Latitude': data['coordinates'][0],
                'Longitude': data['coordinates'][1]
            })

def get_coordinates(address):
    # Check CSV first
    existing_addresses = load_addresses_from_csv()
    if address in existing_addresses:
        return existing_addresses[address]['coordinates']

    # Check cache second
    if address in geocode_cache:
        return geocode_cache[address]

    # If not found, call OpenStreetMap Nominatim API
    base_url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": address,
        "format": "json",
        "limit": 1
    }
    headers = {
        # Use a real contact email as required by Nominatim's policy
        "User-Agent": "KargoWareRoutePlanner/1.0 (azizpob11@gmail.com)"
    }
    try:
        response = requests.get(base_url, params=params, headers=headers, timeout=10)
        if response.status_code != 200:
            print(f"Error: Nominatim API returned status {response.status_code}")
            return None
        # Check if the response is HTML (rate-limited or blocked)
        content_type = response.headers.get('Content-Type', '')
        if 'html' in content_type.lower() or response.text.strip().startswith('<!DOCTYPE html'):
            print("Error: Nominatim API returned HTML instead of JSON. You may be rate-limited or blocked. Try again later or use a different User-Agent/email.")
            return None
        try:
            data = response.json()
        except Exception as e:
            print(f"Error decoding JSON from Nominatim API: {e}")
            return None
        if data:
            location = data[0]
            coords = (float(location["lat"]), float(location["lon"]))
            # Cache the result
            geocode_cache[address] = coords
            return coords
        else:
            print("Error: Address not found in OpenStreetMap Nominatim API")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        return None

def get_road_network(center_point):
    # Create a cache key based on the center point
    cache_key = f"{center_point[0]}_{center_point[1]}"
    if cache_key not in road_network_cache:
        # Get the road network for the area with reduced detail level
        G = ox.graph_from_point(center_point, dist=5000, network_type='drive', simplify=True)
        road_network_cache[cache_key] = G
    return road_network_cache[cache_key]

def get_road_route(start_point, end_point):
    # Get the road network for the area between the two points
    center_point = ((start_point[0] + end_point[0])/2, (start_point[1] + end_point[1])/2)
    G = get_road_network(center_point)
    # Get the nearest nodes to our points
    orig_node = ox.nearest_nodes(G, start_point[1], start_point[0])
    dest_node = ox.nearest_nodes(G, end_point[1], end_point[0])
    # Get the shortest path
    route = nx.shortest_path(G, orig_node, dest_node, weight='length')
    # Get the route coordinates
    route_coords = [(G.nodes[node]['y'], G.nodes[node]['x']) for node in route]
    # Calculate the actual road distance using the path length
    route_distance = nx.shortest_path_length(G, orig_node, dest_node, weight='length') / 1000  # Convert to km
    return route_coords, route_distance

def calculate_route_segment(args):
    start_point, end_point, i = args
    road_route, segment_distance = get_road_route(start_point, end_point)
    return i, road_route, segment_distance

def create_distance_matrix(coords):
    size = len(coords)
    matrix = []
    for i in range(size):
        row = []
        for j in range(size):
            # Use geodesic distance for initial route planning
            dist = geodesic(coords[i], coords[j]).kilometers
            row.append(int(dist * 1000))  # Convert to meters
        matrix.append(row)
    return matrix

def solve_vrp(distance_matrix, demands, vehicle_capacities, time_windows=None, depot=0):
    num_locations = len(distance_matrix)
    num_vehicles = len(vehicle_capacities)
    manager = pywrapcp.RoutingIndexManager(num_locations, num_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    # Distance callback
    def distance_callback(from_index, to_index):
        return distance_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Capacity constraint
    def demand_callback(from_index):
        return demands[manager.IndexToNode(from_index)]
    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        vehicle_capacities,  # vehicle maximum capacities
        True,  # start cumul to zero
        'Capacity')

    # Time window constraint (optional)
    if time_windows is not None:
        def time_callback(from_index, to_index):
            return distance_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
        time_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.AddDimension(
            time_callback_index,
            30,  # allow waiting time
            100000,  # maximum time per vehicle
            False,  # Don't force start cumul to zero
            'Time')
        time_dimension = routing.GetDimensionOrDie('Time')
        for location_idx, (open_time, close_time) in enumerate(time_windows):
            index = manager.NodeToIndex(location_idx)
            time_dimension.CumulVar(index).SetRange(open_time, close_time)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    search_parameters.time_limit.seconds = 30

    solution = routing.SolveWithParameters(search_parameters)

    routes = []
    if solution:
        for vehicle_id in range(num_vehicles):
            index = routing.Start(vehicle_id)
            route = []
            route_load = 0
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                route.append(node)
                route_load += demands[node]
                index = solution.Value(routing.NextVar(index))
            route.append(manager.IndexToNode(index))  # End at depot
            routes.append(route)
        return routes
    else:
        return None

def create_map(route, locations):
    # Create a map centered on the first location
    m = folium.Map(location=locations[route[0]], zoom_start=13, tiles='OpenStreetMap')
    # Add markers for each location with numbers
    for i, loc_name in enumerate(route):
        coords = locations[loc_name]
        # Make the branch marker red, others blue
        is_branch = "Branch" in loc_name
        folium.Marker(
            location=coords,
            popup=f'Stop {i+1}: {loc_name}',
            icon=folium.Icon(color='red' if is_branch else 'blue', icon='info-sign')
        ).add_to(m)
    # Add actual road routes between points using parallel processing
    total_road_distance = 0
    route_segments = []
    # Prepare arguments for parallel processing
    route_args = []
    for i in range(len(route)-1):
        start_point = locations[route[i]]
        end_point = locations[route[i+1]]
        route_args.append((start_point, end_point, i))
    # Process routes in parallel
    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(executor.map(calculate_route_segment, route_args))
    # Sort results by index and add to map
    results.sort(key=lambda x: x[0])
    for _, road_route, segment_distance in results:
        total_road_distance += segment_distance
        folium.PolyLine(
            locations=road_route,
            color='blue',
            weight=3,
            opacity=0.8
        ).add_to(m)
    return m._repr_html_(), total_road_distance

@app.route('/', methods=['GET', 'POST'])
def show_map():
    locations = {}
    addresses_data = {}  # Store both coordinates and addresses
    error_message = None
    if request.method == 'POST':
        # Get branch address
        branch_address = request.form.get('branch_address')
        if branch_address:
            branch_coords = get_coordinates(branch_address)
            if branch_coords:
                locations["Branch"] = branch_coords
                addresses_data["Branch"] = {
                    'address': branch_address,
                    'coordinates': branch_coords
                }
            else:
                error_message = "Could not find coordinates for branch address"
        # Get delivery addresses
        delivery_addresses = request.form.getlist('delivery_address[]')
        for i, address in enumerate(delivery_addresses):
            if address.strip():  # Only process non-empty addresses
                coords = get_coordinates(address)
                if coords:
                    location_name = f"Delivery {i+1}"
                    locations[location_name] = coords
                    addresses_data[location_name] = {
                        'address': address,
                        'coordinates': coords
                    }
                else:
                    error_message = f"Could not find coordinates for delivery address {i+1}"
    # If no locations were provided or there was an error, show the form
    if not locations or error_message:
        template = '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Route Planner</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                .container { margin-top: 20px; }
                .address-form { margin-bottom: 20px; }
                .error-message { color: red; margin-bottom: 15px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Delivery Route Planner</h1>
                {% if error_message %}
                <div class="alert alert-danger">{{ error_message }}</div>
                {% endif %}
                <form method="POST">
                    <div class="address-form">
                        <h3>Branch Address</h3>
                        <input type="text" name="branch_address" class="form-control" placeholder="Enter branch address" required>
                    </div>
                    <div class="address-form">
                        <h3>Delivery Addresses</h3>
                        <div id="delivery-addresses">
                            <input type="text" name="delivery_address[]" class="form-control mb-2" placeholder="Enter delivery address">
                        </div>
                        <button type="button" class="btn btn-secondary" onclick="addAddressField()">Add Another Address</button>
                    </div>
                    <button type="submit" class="btn btn-primary">Calculate Route</button>
                </form>
            </div>
            <script>
                function addAddressField() {
                    const container = document.getElementById('delivery-addresses');
                    const input = document.createElement('input');
                    input.type = 'text';
                    input.name = 'delivery_address[]';
                    input.className = 'form-control mb-2';
                    input.placeholder = 'Enter delivery address';
                    container.appendChild(input);
                }
            </script>
        </body>
        </html>
        '''
        return render_template_string(template, error_message=error_message)
    # Save addresses to CSV
    save_addresses_to_csv(addresses_data)
    # Calculate the route (VRP)
    names = list(locations.keys())
    coords = list(locations.values())
    distance_matrix = create_distance_matrix(coords)
    # Example: 1kg per delivery, depot is index 0 (Branch)
    demands = [0] + [1] * (len(coords) - 1)
    vehicle_capacities = [20, 20, 20]  # 3 drivers, 20kg each
    routes = solve_vrp(distance_matrix, demands, vehicle_capacities, depot=0)
    if not routes:
        error_message = "No solution found for the VRP. Try fewer deliveries or increase vehicle capacity."
        # ... existing code ...
        return render_template_string(template, error_message=error_message)
    # Prepare route info for display (flattened for now, can be improved)
    route = []
    for vehicle_id, vehicle_route in enumerate(routes):
    # Only include routes that visit at least one delivery (not just depot)
      if len(vehicle_route) > 2:
        for idx in vehicle_route:
            route.append(names[idx])
    # Optionally, if you want to show each vehicle's route separately, you can do so here
    # Create the map with actual road routes
    map_html, total_road_distance = create_map(route, locations)
    # Calculate distances between consecutive stops
    distances = []
    for i in range(1, len(route)):
        start_point = locations[route[i-1]]
        end_point = locations[route[i]]
        road_route, segment_distance = get_road_route(start_point, end_point)
        distances.append(segment_distance)
    # Create the HTML template for showing the map
    template = '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Route Map</title>
        <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
        <meta http-equiv="Pragma" content="no-cache">
        <meta http-equiv="Expires" content="0">
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            #map { height: 600px; }
            .container { margin-top: 20px; }
            .route-details { margin-top: 20px; }
            .stop-item { 
                margin-bottom: 10px;
                padding: 15px;
                border-radius: 5px;
                background-color: #f8f9fa;
            }
            .stop-number { 
                display: inline-block;
                width: 40px;
                height: 40px;
                line-height: 40px;
                text-align: center;
                background-color: #007bff;
                color: white;
                border-radius: 50%;
                margin-right: 15px;
                font-weight: bold;
                font-size: 1.2em;
            }
            .first-stop { background-color: #dc3545; }
            .route-instructions {
                background-color: #e9ecef;
                padding: 20px;
                border-radius: 5px;
                margin-top: 20px;
            }
            .instruction-step {
                margin-bottom: 10px;
                padding: 10px;
                border-left: 4px solid #007bff;
            }
            .distance-info {
                color: #6c757d;
                font-size: 0.9em;
                margin-top: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Delivery Route Map</h1>
            <div class="alert alert-info">
                <h4>Total Route Distance: {{ total_road_distance|round(2) }} km (Actual Road Distance)</h4>
            </div>
            <div class="row">
                <div class="col-md-8">
                    <div id="map">
                        {{ map_html|safe }}
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="route-instructions">
                        <h3>Delivery Route Instructions</h3>
                        {% for i, stop in enumerate(route) %}
                        <div class="instruction-step">
                            <div class="d-flex align-items-center">
                                <span class="stop-number {% if i == 0 %}first-stop{% endif %}">{{ i + 1 }}</span>
                                <div>
                                    <strong>{{ stop }}</strong>
                                    <div>{{ addresses_data[stop]['address'] }}</div>
                                    {% if i > 0 %}
                                    <div class="distance-info">
                                        Road Distance from previous stop: {{ distances[i-1]|round(2) }} km
                                    </div>
                                    {% endif %}
                                </div>
                            </div>
                        </div>
                        {% endfor %}
                    </div>
                </div>
            </div>
            <div class="mt-3">
                <a href="/" class="btn btn-primary">Plan Another Route</a>
            </div>
        </div>
    </body>
    </html>
    '''
    response = make_response(render_template_string(template, 
                                map_html=map_html,
                                total_road_distance=total_road_distance,
                                route=route,
                                enumerate=enumerate,
                                distances=distances,
                                addresses_data=addresses_data))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

if __name__ == '__main__':
    print("Starting Flask application...")
    app.run(debug=True, host='0.0.0.0', port=5000)
