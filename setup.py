#!/usr/bin/env python

from setuptools import find_packages, setup


setup(
    name='bvh',
    version='0.4',
    description='Python module for parsing BVH mocap files',
    author='20Tab S.r.l.',
    author_email='info@20tab.com',
    url='https://github.com/20tab/bvh-python',
    packages=find_packages(include=['bvh', 'bvh.*']),
    install_requires=['numpy>=1.24', 'pygame>=2.5', 'gymnasium>=0.29', 'stable-baselines3>=2.3'],
    entry_points={'console_scripts': ['bvh-play=bvh.viewer:main', 'bvh-train-ppo=bvh.train:main']},
)

