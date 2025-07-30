import numpy as np
import os
import openpnm as op
import porespy as ps
import re
from tqdm import tqdm
import torch
import argparse

def extract_number(filename):
    match = re.search(r'image_(\d+)\.raw', filename)
    if match:
        return int(match.group(1))
    else:
        return -1

def generate_network_params_and_graph(image_save_path, image_number, im, voxel_size=1.0):
    """
    Generates network parameters (saved to network_params.npz) and graph data (saved to graph_data.pt).
    Includes node and edge features derived from pore and throat properties.
    """

    # Generate the network from the image
    net = ps.networks.snow2(phases=im, voxel_size=voxel_size)
    pn = op.io.network_from_porespy(net.network)

    # Remove disconnected pores
    h = op.utils.check_network_health(pn)
    op.topotools.trim(network=pn, pores=h['disconnected_pores'])
    h = op.utils.check_network_health(pn)

    # Add geometric and hydraulic models
    pn['pore.diameter'] = pn['pore.equivalent_diameter']
    pn['throat.diameter'] = pn['throat.inscribed_diameter']
    pn['throat.spacing'] = pn['throat.total_length']

    # Multiple hydraulic size factors
    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.pyramids_and_cuboids)
    pn.regenerate_models()
    hydraulic_factors_pyramids = pn['throat.hydraulic_size_factors'].copy()

    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.cones_and_cylinders)
    pn.regenerate_models()
    hydraulic_factors_cones = pn['throat.hydraulic_size_factors'].copy()

    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.trapezoids_and_rectangles)
    pn.regenerate_models()
    hydraulic_factors_trapezoids = pn['throat.hydraulic_size_factors'].copy()

    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.cubes_and_cuboids)
    pn.regenerate_models()
    hydraulic_factors_cubes = pn['throat.hydraulic_size_factors'].copy()

    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.squares_and_rectangles)
    pn.regenerate_models()
    hydraulic_factors_squares = pn['throat.hydraulic_size_factors'].copy()

    # Pore surface area
    pn.add_model(propname='pore.pore_surface_area', model=op.models.geometry.pore_surface_area.cube)
    pn.regenerate_models()
    pore_surface_area_cube = pn['pore.pore_surface_area'].copy()

    pn.add_model(propname='pore.pore_surface_area', model=op.models.geometry.pore_surface_area.sphere)
    pn.regenerate_models()
    pore_surface_area_sphere = pn['pore.pore_surface_area'].copy()

    # Pore volume
    pn.add_model(propname='pore.pore_volume', model=op.models.geometry.pore_volume.cube)
    pn.regenerate_models()
    pore_volume_cube = pn['pore.pore_volume'].copy()

    pn.add_model(propname='pore.pore_volume', model=op.models.geometry.pore_volume.sphere)
    pn.regenerate_models()
    pore_volume_sphere = pn['pore.pore_volume'].copy()

    # Throat cross sectional area
    pn.add_model(propname='throat.throat_cross_sectional_area', model=op.models.geometry.throat_cross_sectional_area.cuboid)
    pn.regenerate_models()
    throat_area_cuboid = pn['throat.throat_cross_sectional_area'].copy()

    pn.add_model(propname='throat.throat_cross_sectional_area', model=op.models.geometry.throat_cross_sectional_area.cylinder)
    pn.regenerate_models()
    throat_area_cylinder = pn['throat.throat_cross_sectional_area'].copy()

    # Throat perimeter
    pn.add_model(propname='throat.throat_perimeter', model=op.models.geometry.throat_perimeter.cuboid)
    pn.regenerate_models()
    throat_perimeter_cuboid = pn['throat.throat_perimeter'].copy()

    pn.add_model(propname='throat.throat_perimeter', model=op.models.geometry.throat_perimeter.cylinder)
    pn.regenerate_models()
    throat_perimeter_cylinder = pn['throat.throat_perimeter'].copy()

    # Extract network data
    P12_np = pn['throat.conns']
    Nt = P12_np.shape[0]
    Np = pn.Np

    im_shape = im.shape
    mu = 1.0
    delta_p = 10.0
    L = im_shape[0] * voxel_size
    A_s = im_shape[1] * im_shape[2] * voxel_size**2
    c = mu * L / (A_s * delta_p)

    inlet_pores = pn.pores('xmin')
    outlet_pores = pn.pores('xmax')

    # Pore features
    pore_diameter = pn['pore.diameter']
    pore_inscribed_diameter = pn['pore.inscribed_diameter']
    pore_extended_diameter = pn['pore.extended_diameter']
    pore_coordination_number = pn['pore.coordination_number']

    pore_features = np.column_stack([
        pore_diameter,
        pore_inscribed_diameter,
        pore_extended_diameter,
        pore_coordination_number,
        pore_surface_area_cube,
        pore_surface_area_sphere,
        pore_volume_cube,
        pore_volume_sphere
    ])

    # Throat features
    throat_diameter = pn['throat.diameter']
    throat_inscribed_diameter = pn['throat.inscribed_diameter']
    throat_total_length = pn['throat.total_length']
    throat_direct_length = pn['throat.direct_length']
    throat_cross_sectional_area = pn['throat.cross_sectional_area']
    throat_equivalent_diameter = pn['throat.equivalent_diameter']

    def split_3col(array_3col):
        return array_3col[:,0], array_3col[:,1], array_3col[:,2]

    hf_pyr_1, hf_pyr_2, hf_pyr_3 = split_3col(hydraulic_factors_pyramids)
    hf_cones_1, hf_cones_2, hf_cones_3 = split_3col(hydraulic_factors_cones)
    hf_trap_1, hf_trap_2, hf_trap_3 = split_3col(hydraulic_factors_trapezoids)
    hf_cubes_1, hf_cubes_2, hf_cubes_3 = split_3col(hydraulic_factors_cubes)
    hf_squares_1, hf_squares_2, hf_squares_3 = split_3col(hydraulic_factors_squares)

    throat_features = np.column_stack([
        throat_diameter,
        throat_inscribed_diameter,
        throat_total_length,
        throat_direct_length,
        throat_cross_sectional_area,
        throat_equivalent_diameter,
        hf_pyr_1, hf_pyr_2, hf_pyr_3,
        hf_cones_1, hf_cones_2, hf_cones_3,
        hf_trap_1, hf_trap_2, hf_trap_3,
        hf_cubes_1, hf_cubes_2, hf_cubes_3,
        hf_squares_1, hf_squares_2, hf_squares_3,
        throat_area_cuboid,
        throat_area_cylinder,
        throat_perimeter_cuboid,
        throat_perimeter_cylinder
    ])

    params = {
        'P12': P12_np,
        'Nt': Nt,
        'Np': Np,
        'inlet_pores': inlet_pores,
        'outlet_pores': outlet_pores,
        'c': c,
        'voxel_size': voxel_size,
        'im_shape': im_shape,
    }
    params_save_path = os.path.join(image_save_path, 'network_params.npz')
    np.savez_compressed(params_save_path, **params)
    print(f"Saved network parameters for image_{image_number:04d} to {params_save_path}")

    edge_index = torch.tensor(P12_np.T, dtype=torch.long)
    x = torch.tensor(pore_features, dtype=torch.float32)
    edge_attr = torch.tensor(throat_features, dtype=torch.float32)

    graph_data = {
        'edge_index': edge_index,
        'x': x,
        'edge_attr': edge_attr
    }

    graph_pt_path = os.path.join(image_save_path, 'graph_data.pt')
    torch.save(graph_data, graph_pt_path)
    print(f"Saved graph data for image_{image_number:04d} to {graph_pt_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_image_dir', type=str, required=True, help='Path to the directory containing .raw images')
    parser.add_argument('--save_path', type=str, default='data', help='Directory to save generated data')
    parser.add_argument('--start_index', type=int, default=533, help='Start index for image processing')
    parser.add_argument('--end_index', type=int, default=4000, help='End index for image processing')
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)

    raw_image_files = [f for f in os.listdir(args.raw_image_dir) if f.endswith('.raw')]
    raw_image_files_sorted = sorted(raw_image_files, key=extract_number)

    images_to_process = [
        f for f in raw_image_files_sorted
        if args.start_index <= extract_number(f) <= args.end_index
    ]

    print(f"Number of images to process: {len(images_to_process)}")

    for raw_filename in tqdm(images_to_process, desc="Processing Images"):
        raw_file_path = os.path.join(args.raw_image_dir, raw_filename)
        image_number = extract_number(raw_filename)
        if image_number == -1:
            print(f"Skipping file with unexpected name format: {raw_filename}")
            continue

        original_shape = (128, 128, 128)
        dtype = np.uint8
        with open(raw_file_path, 'rb') as f:
            im = np.fromfile(f, dtype=dtype).reshape(original_shape)

        im = 1 - im  # Invert image

        image_save_path = os.path.join(args.save_path, f"image_{image_number:04d}")
        os.makedirs(image_save_path, exist_ok=True)

        original_image_path = os.path.join(image_save_path, 'original_image.npy')
        np.save(original_image_path, im)
        print(f"Original image saved to {original_image_path}")

        generate_network_params_and_graph(image_save_path, image_number, im, voxel_size=1.0)

    print("All images processed successfully.")

if __name__ == '__main__':
    main()



